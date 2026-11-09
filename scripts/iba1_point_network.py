"""Pretrained ResNet18 features with a center-heatmap head; no boundary prediction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class PointNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.lateral = nn.ModuleList(nn.Conv2d(channels, 32, 1)
                                     for channels in (64, 128, 256, 512))
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.head[-1].bias, -2.19)

    def forward(self, x):
        shape = x.shape[-2:]
        e = self.encoder
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        features = []
        for layer in (e.layer1, e.layer2, e.layer3, e.layer4):
            x = layer(x)
            features.append(x)
        target_shape = features[0].shape[-2:]
        features = [F.interpolate(conv(feature), size=target_shape, mode="bilinear",
                                  align_corners=False)
                    for conv, feature in zip(self.lateral, features, strict=True)]
        logits = self.head(torch.cat(features, dim=1))
        return F.interpolate(logits, size=shape, mode="bilinear", align_corners=False)


def focal_loss(logits, target):
    """Gaussian focal loss: clicked centers positive, softened neighborhood negative."""
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    positive = target.eq(1).float()
    negative = target.lt(1).float()
    pos_loss = -p.log() * (1 - p).pow(2) * positive
    neg_loss = -(1 - p).log() * p.pow(2) * (1 - target).pow(4) * negative
    return (pos_loss.sum() + neg_loss.sum()) / positive.sum().clamp_min(1)


def normalize_gray(image):
    image = np.asarray(image, dtype="float32")
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("requires a finite nonempty grayscale image")
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / max(float(high - low), 1e-6), 0, 1)


def rgb_tensor(gray, device):
    gray = np.ascontiguousarray(gray)
    tensor = torch.from_numpy(gray).to(device=device, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor[None]
    tensor = tensor[:, None].expand(-1, 3, -1, -1)
    mean = tensor.new_tensor([.485, .456, .406])[None, :, None, None]
    std = tensor.new_tensor([.229, .224, .225])[None, :, None, None]
    return (tensor - mean) / std


def tile_starts(length, size=256, stride=192):
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


@torch.no_grad()
def tiled_scores(model, image, device, *, size=256, stride=192):
    model.eval()
    gray = normalize_gray(image)
    height, width = gray.shape
    padded = np.pad(gray, ((0, max(0, size - height)), (0, max(0, size - width))), mode="edge")
    accumulated = np.zeros(padded.shape, "float32")
    weights = np.zeros(padded.shape, "float32")
    window = np.maximum(np.outer(np.hanning(size), np.hanning(size)), .05).astype("float32")
    for y in tile_starts(padded.shape[0], size, stride):
        for x in tile_starts(padded.shape[1], size, stride):
            crop = padded[y:y + size, x:x + size]
            scores = model(rgb_tensor(crop, device)).sigmoid()[0, 0].cpu().numpy()
            accumulated[y:y + size, x:x + size] += scores * window
            weights[y:y + size, x:x + size] += window
    if np.any(weights == 0):
        raise RuntimeError("uncovered inference pixels")
    return (accumulated / weights)[:height, :width]
