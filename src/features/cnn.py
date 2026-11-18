"""Frozen ImageNet-pretrained ResNet-18 used as a patch feature extractor (no training).
CNN 特徵擷取：ResNet-18 只當「固定的特徵擷取器」：不訓練、不微調，權重從頭到尾不變，
作用只是把每張 224x224 照片轉成 28x28 個 384 維的 patch 特徵向量。

    image 224x224x3
      -> conv1 + layer1                    (56x56x64)
      -> layer2   28x28x128  --------------------------+
      -> layer3   14x14x256  -> upsample to 28x28 -----+-> concatenate -> 28x28x384
    every map is first averaged over a 3x3 neighbourhood, so each patch also describes its surroundings.

Why the middle layers: layer1 only sees tiny edges; layer4 is specialised for ImageNet classes and
too coarse (7x7). layer2 + layer3 describe local texture and shape at a useful resolution
(the same choice as PatchCore, Roth et al., CVPR 2022).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LAYER_ORDER = ("layer1", "layer2", "layer3", "layer4")


def pick_device() -> torch.device:
    """GPU (CUDA or Apple MPS) when available, otherwise CPU. CPU is fast enough for this project."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResNetPatchExtractor:
    name = "resnet18"

    def __init__(self, layers=("layer2", "layer3"), pretrained=True, neighborhood=3,
                 batch_size=16, device=None):
        import torchvision

        unknown = set(layers) - set(LAYER_ORDER)
        if unknown:
            raise ValueError(f"Unknown ResNet layers: {sorted(unknown)}")
        if int(neighborhood) % 2 == 0:
            raise ValueError("neighborhood must be odd (1, 3, 5, ...)")
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)  # first run downloads ~45 MB of weights
        net.eval()                          # inference mode: BatchNorm uses its stored statistics
        for param in net.parameters():
            param.requires_grad_(False)     # frozen: no weight is ever updated
        self.layers = [name for name in LAYER_ORDER if name in layers]
        self.neighborhood = int(neighborhood)
        self.batch_size = int(batch_size)
        self.device = torch.device(device) if device else pick_device()
        self.net = net.to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _feature_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        net = self.net
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        maps = []
        for name in LAYER_ORDER:
            x = getattr(net, name)(x)
            if name in self.layers:
                maps.append(x)
            if name == self.layers[-1]:
                break                       # deeper layers are never computed
        return maps

    @torch.no_grad()
    def extract(self, images: np.ndarray, desc: str = "features") -> np.ndarray:
        """uint8 images (N, H, W, 3) -> float32 patch features (N, H/8, W/8, D)."""
        out = []
        for start in tqdm(range(0, len(images), self.batch_size), desc=desc, leave=False):
            batch = torch.from_numpy(np.ascontiguousarray(images[start:start + self.batch_size]))
            x = batch.to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std           # same normalisation as in ImageNet training
            maps = self._feature_maps(x)
            size = maps[0].shape[-2:]                # grid of the first layer (28x28 for layer2)
            pooled = []
            for fmap in maps:
                if self.neighborhood > 1:            # 3x3 average: add neighbourhood context
                    fmap = F.avg_pool2d(fmap, self.neighborhood, stride=1,
                                        padding=self.neighborhood // 2, count_include_pad=False)
                if fmap.shape[-2:] != size:          # layer3 is 14x14 -> resize to 28x28
                    fmap = F.interpolate(fmap, size=size, mode="bilinear", align_corners=False)
                pooled.append(fmap)
            feats = torch.cat(pooled, dim=1).permute(0, 2, 3, 1)   # (B, h, w, D)
            out.append(feats.float().cpu().numpy())
        return np.concatenate(out)
