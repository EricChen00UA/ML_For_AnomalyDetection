"""Patch feature extractors.
特徵擷取：把每張 224x224 照片轉成 patch 特徵向量的網格 (N, h, w, D)，
後面的正常模型 (PCA / k-means / k-NN / One-Class SVM / GMM) 都只看這些向量，不直接看像素。

All extractors share one interface:  extract(images uint8 (N, H, W, 3)) -> (N, h, w, D) float32
    resnet18     frozen ImageNet-pretrained CNN, 28x28 grid, D = 384   (main method)
    vit_b16      frozen ImageNet-pretrained Vision Transformer, 14x14 grid, D = 1536   (second backbone)
    handcrafted  HOG-style gradients + LBP texture + colour statistics, 28x28 grid   (baseline, RQ2)
"""
from __future__ import annotations


def build_extractor(cfg: dict):
    name = cfg["features"]["extractor"]
    params = dict(cfg["features"].get(name, {}))
    params.pop("standardize", None)  # done in step 2, because it needs the training statistics
    if name == "resnet18":
        from .cnn import ResNetPatchExtractor

        return ResNetPatchExtractor(**params)
    if name == "vit_b16":
        from .vit import ViTPatchExtractor

        return ViTPatchExtractor(**params)
    if name == "handcrafted":
        from .handcrafted import HandcraftedExtractor

        return HandcraftedExtractor(**params)
    raise ValueError(f"Unknown feature extractor '{name}' (use resnet18, vit_b16 or handcrafted)")
