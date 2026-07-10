"""
CNN for LPBF layer image analysis.
ResNet-style backbone with spatial attention.
Input: (B, 3, 128, 128) layer images.
Output: 64-dim feature vector + defect scores + quality score.
"""

import torch
import torch.nn as nn
from typing import Dict


class _ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.branch = nn.Sequential(
            _ConvBNReLU(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.branch(x))


class LayerCNN(nn.Module):
    def __init__(self, feature_dim: int = 64):
        super().__init__()

        # 128 → 64 → 32 → 16 → 8
        self.backbone = nn.Sequential(
            _ConvBNReLU(3, 32, stride=2),
            _ResBlock(32),
            _ConvBNReLU(32, 64, stride=2),
            _ResBlock(64),
            _ResBlock(64),
            _ConvBNReLU(64, 128, stride=2),
            _ResBlock(128),
            _ResBlock(128),
            _ConvBNReLU(128, 256, stride=2),
            _ResBlock(256),
        )

        # Spatial attention
        self.attention = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.feature_proj = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, feature_dim),
        )

        self.defect_head = nn.Sequential(
            nn.Linear(feature_dim, 32), nn.ReLU(),
            # [porosity_vis, surface_defect, track_irregularity, balling, spatter]
            nn.Linear(32, 5), nn.Sigmoid(),
        )

        self.quality_head = nn.Sequential(
            nn.Linear(feature_dim, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        attn = self.attention(feats)
        attended = feats * attn
        pooled = self.gap(attended).flatten(1)
        features = self.feature_proj(pooled)

        return {
            'features':     features,
            'defects':      self.defect_head(features),
            'quality':      self.quality_head(features),
            'attention_map': attn,
        }
