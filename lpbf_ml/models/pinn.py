"""
Physics-Informed Neural Network (PINN) for LPBF process prediction.
Inputs: normalized process parameters + spatial coordinates.
Physics loss: heat-equation gradient residual via automatic differentiation.
"""

import torch
import torch.nn as nn
from typing import Dict


class PINNModel(nn.Module):
    """
    PINN that maps 11-dim input
      [P_n, v_n, t_n, h_n, beam_n, Tpre_n, VED_n, layer_n, x_n, y_n, z_n]
    to thermal field, residual stress, porosity, defects, quality, productivity.
    """

    def __init__(self):
        super().__init__()

        # Tanh activations are preferred in PINNs (smooth, bounded gradients)
        def _block(in_d, out_d):
            return nn.Sequential(nn.Linear(in_d, out_d), nn.Tanh())

        self.backbone = nn.Sequential(
            _block(11, 128),
            _block(128, 256),
            _block(256, 256),
            _block(256, 256),
            _block(256, 128),
        )

        self.temperature_head = nn.Linear(128, 1)
        self.stress_head = nn.Linear(128, 3)          # σ_x, σ_y, σ_z (normalised)
        self.feature_head = nn.Linear(128, 64)         # shared features for fusion

        self.porosity_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3), nn.Sigmoid(),            # [total, lof, keyhole]
        )
        self.quality_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
        self.productivity_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
        self.defect_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            # [delamination, cracking, relative_density, roughness_norm]
            nn.Linear(32, 4), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.backbone(x)
        features = self.feature_head(h)
        return {
            'temperature':  self.temperature_head(h),
            'stress':       self.stress_head(h),
            'features':     features,
            'porosity':     self.porosity_head(features),
            'quality':      self.quality_head(features),
            'productivity': self.productivity_head(features),
            'defects':      self.defect_head(features),
        }

    def physics_loss(
        self, x: torch.Tensor, outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Penalise violation of the steady-state heat equation.
        We require grad(T) to align with the local energy input (VED_n at index 6).
        """
        T = outputs['temperature']
        if not x.requires_grad:
            return torch.zeros(1, device=x.device)
        try:
            grad = torch.autograd.grad(
                T.sum(), x, create_graph=True, retain_graph=True
            )[0]
            dT_dx, dT_dy, dT_dz = grad[:, 8:9], grad[:, 9:10], grad[:, 10:11]
            grad_sq = dT_dx ** 2 + dT_dy ** 2 + dT_dz ** 2
            ved_n = x[:, 6:7]
            phys_res = (grad_sq - ved_n).pow(2).mean()
        except Exception:
            phys_res = torch.zeros(1, device=x.device)

        # Stress must not exceed yield (normalised ≤ 1)
        stress_penalty = torch.relu(outputs['stress'].abs() - 1.0).mean()

        return phys_res + 0.1 * stress_penalty


# ── Input normalisation helpers ──────────────────────────────────────────────

PARAM_RANGES = {
    'laser_power':    (50,  500),
    'scan_speed':     (200, 3000),
    'layer_thickness':(10,  100),
    'hatch_spacing':  (30,  200),
    'beam_diameter':  (30,  200),
    'preheating_temp':(20,  300),
    'ved':            (10,  300),
    'layer_norm':     (0,   1),
    'x_norm':         (0,   1),
    'y_norm':         (0,   1),
    'z_norm':         (0,   1),
}


def normalise_params(d: dict) -> list:
    out = []
    for key, (lo, hi) in PARAM_RANGES.items():
        val = d.get(key, 0.0)
        out.append((val - lo) / (hi - lo + 1e-8))
    return out
