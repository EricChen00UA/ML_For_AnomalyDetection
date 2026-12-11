"""Frozen ImageNet-pretrained ViT-B/16 used as a patch feature extractor (no training).
ViT 特徵擷取：Vision Transformer 把照片切成 14x14 個 16x16 像素的小方塊 (token)，每個 token 經過 12 個
Transformer block，每一層都能「看」整張圖 (self-attention)。跟 ResNet-18 一樣權重固定不訓練，只拿中間層的輸出。

    image 224x224x3
      -> cut into 14x14 patches of 16x16 pixels, each turned into a 768-d token     (conv_proj)
      -> add a class token and the position embeddings
      -> 12 transformer blocks (self-attention + MLP)
      -> tokens after block 6 and block 9, each 14x14x768 -> concatenate -> 14x14x1536
    every map is first averaged over a 3x3 neighbourhood, as for ResNet-18.

What differs from ResNet-18 (the point of the comparison):
  - context: self-attention lets every token use information from the whole image, already in
    early blocks; a CNN cell only sees a local window that grows with depth (receptive field).
  - grid: 14x14 tokens of 16x16 pixels, coarser than ResNet's 28x28 cells of 8x8 pixels.
Why blocks 6 and 9: the same relative depth as ResNet's layer2 and layer3 (half and three quarters
of the network); the last blocks are specialised for the ImageNet classification.
Why LayerNorm: the network never uses the raw token values; every block first applies LayerNorm
(ln_1) to its input, so we take the tokens as the next block sees them.
The class token describes the whole image, not a patch, so it is dropped.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .cnn import IMAGENET_MEAN, IMAGENET_STD, pick_device


class ViTPatchExtractor:
    name = "vit_b16"

    def __init__(self, blocks=(6, 9), pretrained=True, layer_norm=True, neighborhood=3,
                 batch_size=16, device=None):
        import torchvision

        if int(neighborhood) % 2 == 0:
            raise ValueError("neighborhood must be odd (1, 3, 5, ...)")
        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.vit_b_16(weights=weights)  # first run downloads ~330 MB of weights
        net.eval()                          # inference mode (no dropout)
        for param in net.parameters():
            param.requires_grad_(False)     # frozen: no weight is ever updated
        n_blocks = len(net.encoder.layers)
        self.blocks = sorted({int(b) for b in blocks})
        if not self.blocks or self.blocks[0] < 1 or self.blocks[-1] > n_blocks:
            raise ValueError(f"ViT blocks must be between 1 and {n_blocks}, got {list(blocks)}")
        self.layer_norm = bool(layer_norm)
        self.neighborhood = int(neighborhood)
        self.batch_size = int(batch_size)
        self.device = torch.device(device) if device else pick_device()
        self.net = net.to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _token_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised images (B, 3, 224, 224) -> one (B, 768, 14, 14) token map per chosen block.
        Same computation as torchvision's VisionTransformer.forward, stopped after the last chosen block."""
        net = self.net
        n = x.shape[0]
        x = net.conv_proj(x)                         # (B, 768, 14, 14): one token per 16x16 patch
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)             # (B, 196, 768), row by row
        x = torch.cat([net.class_token.expand(n, -1, -1), x], dim=1) + net.encoder.pos_embedding
        layers = net.encoder.layers
        maps = []
        for number, block in enumerate(layers, start=1):
            x = block(x)
            if number in self.blocks:
                tokens = x[:, 1:]                    # drop the class token
                if self.layer_norm:                  # as the next block (or the final norm) sees them
                    norm = layers[number].ln_1 if number < len(layers) else net.encoder.ln
                    tokens = norm(tokens)
                maps.append(tokens.transpose(1, 2).reshape(n, -1, h, w))
            if number == self.blocks[-1]:
                break                                # deeper blocks are never computed
        return maps

    @torch.no_grad()
    def extract(self, images: np.ndarray, desc: str = "features") -> np.ndarray:
        """uint8 images (N, 224, 224, 3) -> float32 patch features (N, 14, 14, 768 * number of blocks)."""
        out = []
        for start in tqdm(range(0, len(images), self.batch_size), desc=desc, leave=False):
            batch = torch.from_numpy(np.ascontiguousarray(images[start:start + self.batch_size]))
            x = batch.to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std           # same normalisation as in ImageNet training
            maps = self._token_maps(x)
            if self.neighborhood > 1:                # 3x3 average: add neighbourhood context
                maps = [F.avg_pool2d(m, self.neighborhood, stride=1, padding=self.neighborhood // 2,
                                     count_include_pad=False) for m in maps]
            feats = torch.cat(maps, dim=1).permute(0, 2, 3, 1)   # (B, 14, 14, D)
            out.append(feats.float().cpu().numpy())
        return np.concatenate(out)
