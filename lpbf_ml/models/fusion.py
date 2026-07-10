"""
Fusion model: combines PINN (physics) features with CNN (visual) features
via cross-attention, then predicts Quality, Productivity, Defects, Process
Regime, and epistemic Uncertainty.
"""

import torch
import torch.nn as nn
from typing import Dict


class FusionModel(nn.Module):
    def __init__(self, pinn_dim: int = 64, cnn_dim: int = 64):
        super().__init__()

        # Cross-attention: physics features attend to visual, and vice-versa
        self.p2c_attn = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        self.c2p_attn = nn.MultiheadAttention(64, num_heads=4, batch_first=True)

        fusion_in = pinn_dim + cnn_dim
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_in, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),
        )

        self.quality_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid(),
        )
        self.productivity_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid(),
        )
        # 6 defect channels: [porosity, lof, keyhole, gas_pores, cracking, delamination]
        self.defect_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6), nn.Sigmoid(),
        )
        # 3 regime classes: [lack_of_fusion, optimal, keyhole]
        self.regime_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1),
        )
        # Positive uncertainty estimates via Softplus
        self.uncertainty_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2), nn.Softplus(),
        )

    def forward(
        self, pinn_features: torch.Tensor, cnn_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        pf = pinn_features.unsqueeze(1)   # (B, 1, 64)
        cf = cnn_features.unsqueeze(1)    # (B, 1, 64)

        pf_att, _ = self.p2c_attn(pf, cf, cf)   # physics attends to visual
        cf_att, _ = self.c2p_attn(cf, pf, pf)   # visual attends to physics

        pf_final = pf_att.squeeze(1) + pinn_features   # residual
        cf_final = cf_att.squeeze(1) + cnn_features

        fused = self.fusion_net(torch.cat([pf_final, cf_final], dim=-1))

        return {
            'fused_features': fused,
            'quality':        self.quality_head(fused),
            'productivity':   self.productivity_head(fused),
            'defects':        self.defect_head(fused),
            'regime':         self.regime_head(fused),
            'uncertainty':    self.uncertainty_head(fused),
        }
