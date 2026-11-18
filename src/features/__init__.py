"""Patch feature extractors.
特徵擷取：把每張 224x224 照片轉成 28x28 的「patch 特徵向量」網格 (N, h, w, D)，
後面的 PCA / k-means / k-NN 都只看這些向量，不直接看像素。

Both extractors share one interface:  extract(images uint8 (N, H, W, 3)) -> (N, h, w, D) float32
    resnet18     frozen ImageNet-pretrained CNN, D = 384   (main method)
    handcrafted  HOG-style gradients + LBP texture + colour statistics, D = 50   (baseline, RQ2)
"""
from __future__ import annotations


def build_extractor(cfg: dict):
    name = cfg["features"]["extractor"]
    params = dict(cfg["features"].get(name, {}))
    params.pop("standardize", None)  # done in step 2, because it needs the training statistics
    if name == "resnet18":
        from .cnn import ResNetPatchExtractor

        return ResNetPatchExtractor(**params)
    if name == "handcrafted":
        from .handcrafted import HandcraftedExtractor

        return HandcraftedExtractor(**params)
    raise ValueError(f"Unknown feature extractor '{name}' (use resnet18 or handcrafted)")
