"""
Dataset and training pipeline for PINN → CNN → Fusion (LPBF).
"""

import os
from typing import Dict, List, Optional, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ── Target column layout (10 values, all in [0,1]) ───────────────────────────
# 0  total_porosity  / 0.20
# 1  lof_porosity    / 0.15
# 2  keyhole_poros.  / 0.10
# 3  stress_norm  (von_mises / yield_strength)
# 4  quality_score
# 5  productivity_score
# 6  delamination_risk
# 7  cracking_probability
# 8  relative_density
# 9  roughness_norm  (Ra / 25)
# ─────────────────────────────────────────────────────────────────────────────

def _make_input(p: dict, layer_norm: float, x: float, y: float) -> np.ndarray:
    return np.array([
        (p['laser_power']    - 50)  / 450,
        (p['scan_speed']     - 200) / 2800,
        (p['layer_thickness'] - 10) / 90,
        (p['hatch_spacing']  - 30)  / 170,
        (p.get('beam_diameter', 80) - 30) / 170,
        (p.get('preheating_temp', 25) - 20) / 280,
        (p['ved']            - 10)  / 290,
        layer_norm,
        x, y, layer_norm,
    ], dtype=np.float32)


def _make_target(r: dict) -> np.ndarray:
    por = r['porosity']
    stress = r['stress']
    t = np.array([
        min(1.0, por['total_porosity']    / 0.20),
        min(1.0, por['lof_porosity']      / 0.15),
        min(1.0, por['keyhole_porosity']  / 0.10),
        min(1.0, stress['von_mises_MPa']  / (stress['yield_strength_MPa'] + 1e-6)),
        r['quality_score'],
        r['productivity_score'],
        r['delamination_risk'],
        r['cracking_probability'],
        por['relative_density'],
        r['surface_roughness_um'] / 25.0,
    ], dtype=np.float32)
    return np.clip(t, 0.0, 1.0)


class LPBFDataset(Dataset):
    def __init__(self, simulation_results: List[Dict], pts_per_layer: int = 30):
        self.samples = []
        max_layer = max((r['layer_num'] for r in simulation_results), default=1)

        for r in simulation_results:
            layer_n = r['layer_num'] / max(max_layer, 1)
            p = r['parameters']
            image_chw = r['image'].transpose(2, 0, 1).astype(np.float32)  # (3,H,W)
            target = _make_target(r)

            for _ in range(pts_per_layer):
                x, y = np.random.uniform(0, 1), np.random.uniform(0, 1)
                inp = _make_input(p, layer_n, x, y)
                self.samples.append((inp, image_chw, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        inp, img, tgt = self.samples[idx]
        return torch.FloatTensor(inp), torch.FloatTensor(img), torch.FloatTensor(tgt)


class LPBFTrainer:
    def __init__(self, pinn, cnn, fusion, device: str = 'cpu'):
        self.pinn = pinn.to(device)
        self.cnn = cnn.to(device)
        self.fusion = fusion.to(device)
        self.device = device

        self.opt_pinn = optim.Adam(self.pinn.parameters(), lr=1e-3, weight_decay=1e-5)
        self.opt_cnn  = optim.Adam(self.cnn.parameters(),  lr=1e-3, weight_decay=1e-5)
        self.opt_all  = optim.Adam(
            list(self.pinn.parameters())
            + list(self.cnn.parameters())
            + list(self.fusion.parameters()),
            lr=5e-4, weight_decay=1e-5,
        )

        self.mse = nn.MSELoss()
        self.history: Dict[str, List[float]] = {
            'pinn_loss': [], 'cnn_loss': [], 'fusion_loss': []
        }

    # ── Phase 1: PINN ──────────────────────────────────────────────────────

    def _train_pinn_batch(self, params, targets, phys_w=0.10):
        self.pinn.train()
        params = params.to(self.device).requires_grad_(True)
        targets = targets.to(self.device)
        self.opt_pinn.zero_grad()

        out = self.pinn(params)
        loss = (
            self.mse(out['porosity'],     targets[:, :3])
            + self.mse(out['quality'],    targets[:, 4:5])
            + self.mse(out['productivity'], targets[:, 5:6])
            + self.mse(out['defects'],    targets[:, 6:10])
            + phys_w * self.pinn.physics_loss(params, out)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pinn.parameters(), 1.0)
        self.opt_pinn.step()
        return loss.item()

    # ── Phase 2: CNN ───────────────────────────────────────────────────────

    def _train_cnn_batch(self, images, targets):
        self.cnn.train()
        images = images.to(self.device)
        targets = targets.to(self.device)
        self.opt_cnn.zero_grad()

        out = self.cnn(images)
        loss = (
            self.mse(out['quality'],    targets[:, 4:5])
            + 0.5 * self.mse(out['defects'][:, :3], targets[:, 6:9])
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.cnn.parameters(), 1.0)
        self.opt_cnn.step()
        return loss.item()

    # ── Phase 3: End-to-end fusion ─────────────────────────────────────────

    def _train_fusion_batch(self, params, images, targets):
        self.pinn.train(); self.cnn.train(); self.fusion.train()
        params = params.to(self.device)
        images = images.to(self.device)
        targets = targets.to(self.device)
        self.opt_all.zero_grad()

        pf = self.pinn(params)['features']
        cf = self.cnn(images)['features']
        out = self.fusion(pf, cf)

        defect_tgt = torch.cat([targets[:, :3], targets[:, 6:9]], dim=-1)  # 6-d
        loss = (
            self.mse(out['quality'],      targets[:, 4:5])
            + self.mse(out['productivity'], targets[:, 5:6])
            + 0.3 * self.mse(out['defects'], defect_tgt)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.pinn.parameters())
            + list(self.cnn.parameters())
            + list(self.fusion.parameters()),
            1.0,
        )
        self.opt_all.step()
        return loss.item()

    # ── Public train() ─────────────────────────────────────────────────────

    def train(
        self,
        dataset: LPBFDataset,
        epochs: int = 60,
        batch_size: int = 16,
        progress_callback: Optional[Callable] = None,
    ) -> Dict:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        phase_ep = max(1, epochs // 3)

        # ── PINN phase
        for ep in range(phase_ep):
            total = sum(self._train_pinn_batch(p, t) for p, _, t in loader)
            avg = total / len(loader)
            self.history['pinn_loss'].append(avg)
            if progress_callback:
                progress_callback('pinn', ep + 1, phase_ep, avg)

        # ── CNN phase
        for ep in range(phase_ep):
            total = sum(self._train_cnn_batch(img, t) for _, img, t in loader)
            avg = total / len(loader)
            self.history['cnn_loss'].append(avg)
            if progress_callback:
                progress_callback('cnn', ep + 1, phase_ep, avg)

        # ── Fusion phase
        fusion_ep = epochs - 2 * phase_ep
        for ep in range(fusion_ep):
            total = sum(self._train_fusion_batch(p, img, t) for p, img, t in loader)
            avg = total / len(loader)
            self.history['fusion_loss'].append(avg)
            if progress_callback:
                progress_callback('fusion', ep + 1, fusion_ep, avg)

        return self.history

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        torch.save(self.pinn.state_dict(),   os.path.join(directory, 'pinn.pt'))
        torch.save(self.cnn.state_dict(),    os.path.join(directory, 'cnn.pt'))
        torch.save(self.fusion.state_dict(), os.path.join(directory, 'fusion.pt'))

    def load(self, directory: str):
        kw = dict(map_location=self.device, weights_only=True)
        self.pinn.load_state_dict(  torch.load(os.path.join(directory, 'pinn.pt'),   **kw))
        self.cnn.load_state_dict(   torch.load(os.path.join(directory, 'cnn.pt'),    **kw))
        self.fusion.load_state_dict(torch.load(os.path.join(directory, 'fusion.pt'), **kw))

    # ── Prediction ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, params_t: torch.Tensor, image_t: torch.Tensor) -> Dict:
        self.pinn.eval(); self.cnn.eval(); self.fusion.eval()
        params_t = params_t.to(self.device)
        image_t  = image_t.to(self.device)

        pinn_out = self.pinn(params_t)
        cnn_out  = self.cnn(image_t)
        fuse_out = self.fusion(pinn_out['features'], cnn_out['features'])

        return {'pinn': pinn_out, 'cnn': cnn_out, 'fusion': fuse_out}
