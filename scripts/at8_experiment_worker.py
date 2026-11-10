"""Train and run the experimental 2D AT8 foreground model in the Torch environment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(),
    )


class AT8Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(1, 16)
        self.enc2 = conv_block(16, 32)
        self.bridge = conv_block(32, 48)
        self.dec2 = conv_block(80, 32)
        self.dec1 = conv_block(48, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        fine = self.enc1(image)
        coarse = self.enc2(F.max_pool2d(fine, 2))
        bridge = self.bridge(F.max_pool2d(coarse, 2))
        bridge = F.interpolate(bridge, size=coarse.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec2(torch.cat((coarse, bridge), dim=1))
        decoded = F.interpolate(decoded, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.dec1(torch.cat((fine, decoded), dim=1)))


def normalize(image):
    if image.ndim != 2 or min(image.shape) < 4 or not np.isfinite(image).all():
        raise ValueError("AT8 inference requires a finite 2D image of at least 4 × 4 pixels")
    low, high = np.percentile(image, (1, 99.8))
    return np.clip((image.astype(np.float32) - low) / max(high - low, 1e-6), 0, 1).astype(
        np.float32
    )


def train(model, train_dir, output, device, steps):
    paths = sorted(train_dir.glob("*.npz"))
    if not paths:
        raise ValueError("No training patches")
    images, masks = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as pair:
            images.append(normalize(pair["image"]))
            masks.append(pair["mask"].astype(np.float32))
    images = torch.from_numpy(np.stack(images))[:, None].to(device)
    masks = torch.from_numpy(np.stack(masks))[:, None].to(device)
    if images.shape != masks.shape or not torch.any(masks) or not torch.any(masks == 0):
        raise ValueError("Need aligned training images with both foreground and background")
    rng = np.random.default_rng(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    for _ in range(steps):
        indices = rng.integers(len(paths), size=6).tolist()
        image, mask = images[indices], masks[indices]
        rotation = int(rng.integers(4))
        image, mask = image.rot90(rotation, (-2, -1)), mask.rot90(rotation, (-2, -1))
        if rng.random() < 0.5:
            image, mask = image.flip((-1,)), mask.flip((-1,))
        optimizer.zero_grad()
        logits = model(image)
        probabilities = logits.sigmoid()
        overlap = (probabilities * mask).sum()
        dice_loss = 1 - (2 * overlap + 1) / (probabilities.sum() + mask.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, mask) + dice_loss
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise RuntimeError("Training produced non-finite losses")
    torch.save(model.state_dict(), output)
    output.with_suffix(".json").write_text(json.dumps({
        "model": "AT8Net", "steps": steps, "seed": 42, "learning_rate": 0.001,
        "batch_size": 6, "normalization_percentiles": [1, 99.8], "threshold": 0.5,
        "loss": "binary cross entropy plus soft Dice", "optimizer": "AdamW",
        "train_files": [path.name for path in paths], "losses": losses,
        "torch": torch.__version__, "device": torch.cuda.get_device_name() if device.type == "cuda"
        else "CPU",
    }, indent=2) + "\n")


@torch.inference_mode()
def predict(model, checkpoint, input_dir, output, device):
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(input_dir.glob("*.npy")):
        image = normalize(np.load(path, allow_pickle=False))
        probabilities = model(torch.from_numpy(image)[None, None].to(device)).sigmoid()
        mask = probabilities[0, 0].cpu().numpy() >= 0.5
        np.save(output / path.name, mask, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=350)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AT8Net().to(device)
    if args.mode == "train":
        train(model, args.inputs, args.checkpoint, device, args.steps)
    else:
        if args.output is None:
            parser.error("predict requires --output")
        predict(model, args.checkpoint, args.inputs, args.output, device)


if __name__ == "__main__":
    main()
