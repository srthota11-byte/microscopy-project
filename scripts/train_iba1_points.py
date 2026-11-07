"""Fixed point-supervised adaptation with evaluation labels excluded from worker."""

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from iba1_point_network import PointNet, focal_loss, normalize_gray, rgb_tensor, tiled_scores


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    output = args.experiment / "point-model"
    if output.exists():
        raise FileExistsError(output)
    if not (args.experiment / "cellpose-selection.json").exists():
        raise ValueError("complete Cellpose development selection before point training")
    job_path = args.experiment / "point-job.json"
    job = json.loads(job_path.read_text())
    if not job["train"] or any(r["split"] != "train" for r in job["train"]):
        raise ValueError("training payload contains non-training fields")
    if not torch.cuda.is_available():
        raise RuntimeError("verified CUDA GPU is required for this experiment")
    output.mkdir()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    device = "cuda"
    data = []
    for row in job["train"]:
        if digest(row["input_npy"]) != row["input_sha256"]:
            raise ValueError("training input hash changed")
        path = Path(row["input_npy"])
        gray = normalize_gray(np.load(path, allow_pickle=False))
        target = np.load(path.parent / "center-target.npy", allow_pickle=False)
        if target.shape != gray.shape or not np.isfinite(target).all():
            raise ValueError("training target shape/value invalid")
        points_yx = np.argwhere(target == 1)
        data.append((gray, target, points_yx))
    model = PointNet(pretrained=True).to(device)
    config = {
        "architecture": "ImageNet ResNet18 encoder + 4-scale 32-channel fusion/heatmap head",
        "pretrained_encoder": "ResNet18_Weights.IMAGENET1K_V1",
        "seed": 42, "steps": 1000, "batch_size": 4, "learning_rate": 1e-4,
        "weight_decay": 1e-4, "target_sigma_pixels": 3, "crop_size": 256,
        "foreground_crop_fraction": .7,
        "normalization": "full-image percentiles 1/99, RGB repeat, ImageNet mean/std",
        "augmentation": "random crops; paired flips/90 degree rotations; gain/gamma .8-1.2",
        "loss": "Gaussian focal center loss; targets are not cell boundary masks",
        "checkpoint_policy": "fixed final step, no validation checkpoint selection",
        "training_ids": [r["id"] for r in job["train"]], "job_sha256": digest(job_path),
        "cellpose_selection_sha256": digest(args.experiment / "cellpose-selection.json"),
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy")},
        "gpu": torch.cuda.get_device_name(),
    }
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    config["pretrained_encoder_sha256"] = digest(weight_path)
    (output / "experiment.json").write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-6)
    losses = []
    start = time.perf_counter()
    model.train()
    for step in range(1000):
        images, targets = [], []
        for _ in range(4):
            image, target, centers = random.choice(data)
            height, width = image.shape
            if random.random() < .7 and len(centers):
                cy, cx = centers[random.randrange(len(centers))]
                y = int(np.clip(cy - 128 + random.randint(-96, 96), 0, height - 256))
                x = int(np.clip(cx - 128 + random.randint(-96, 96), 0, width - 256))
            else:
                y, x = random.randint(0, height - 256), random.randint(0, width - 256)
            a, b = image[y:y + 256, x:x + 256], target[y:y + 256, x:x + 256]
            rotations = random.randrange(4)
            a, b = np.rot90(a, rotations), np.rot90(b, rotations)
            if random.random() < .5:
                a, b = a[:, ::-1], b[:, ::-1]
            if random.random() < .5:
                a, b = a[::-1], b[::-1]
            a = np.clip(a * random.uniform(.8, 1.2), 0, 1) ** random.uniform(.8, 1.2)
            images.append(a)
            targets.append(b)
        x_batch = rgb_tensor(np.stack(images), device)
        y_batch = torch.from_numpy(np.stack(targets).copy()).to(device)[:, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x_batch)
            loss = focal_loss(logits, y_batch)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(f"step {step}: loss={losses[-1]:.4f}, seconds={time.perf_counter()-start:.1f}",
                  flush=True)
    checkpoint = output / "point-detector.pt"
    torch.save(model.state_dict(), checkpoint)
    config["training_seconds"] = time.perf_counter() - start
    config["weights_sha256"] = digest(checkpoint)
    config["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
    (output / "experiment.json").write_text(json.dumps(config, indent=2))
    (output / "losses.json").write_text(json.dumps(losses))
    # A fresh object ensures the persisted checkpoint is the one used for inference.
    reloaded = PointNet(pretrained=False).to(device)
    reloaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    (output / "heatmaps").mkdir()
    for row in job["inference"]:
        if row["split"] not in {"development", "evaluation"}:
            raise ValueError("unknown inference split")
        if digest(row["input_npy"]) != row["input_sha256"]:
            raise ValueError("inference input hash changed")
        scores = tiled_scores(reloaded, np.load(row["input_npy"], allow_pickle=False), device)
        np.save(output / "heatmaps" / f"{row['id']}.npy", scores)
    (output / "COMPLETE").write_text("final checkpoint reloaded and inference completed\n")
    print("Point detector training and reload inference completed", flush=True)


if __name__ == "__main__":
    main()
