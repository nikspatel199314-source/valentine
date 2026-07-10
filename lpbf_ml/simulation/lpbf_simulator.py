"""
LPBF (Laser Powder Bed Fusion) process simulator.
Uses analytical thermal models: Rosenthal moving heat source, simplified
Eagar-Tsai melt pool, thermal gradient mechanism for residual stress,
and energy-density-based porosity models.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass
class Material:
    name: str
    density: float           # kg/m³
    thermal_conductivity: float  # W/(m·K)
    specific_heat: float     # J/(kg·K)
    absorptivity: float      # dimensionless
    melting_point: float     # °C
    youngs_modulus: float    # GPa
    yield_strength: float    # MPa
    thermal_expansion: float # 1/K


MATERIALS = {
    'Ti6Al4V': Material(
        name='Ti6Al4V',
        density=4430,
        thermal_conductivity=7.2,
        specific_heat=560,
        absorptivity=0.77,
        melting_point=1660,
        youngs_modulus=114,
        yield_strength=880,
        thermal_expansion=8.6e-6,
    ),
    '316L': Material(
        name='316L Stainless Steel',
        density=8000,
        thermal_conductivity=16.3,
        specific_heat=500,
        absorptivity=0.67,
        melting_point=1400,
        youngs_modulus=200,
        yield_strength=290,
        thermal_expansion=16e-6,
    ),
    'AlSi10Mg': Material(
        name='AlSi10Mg',
        density=2680,
        thermal_conductivity=130,
        specific_heat=910,
        absorptivity=0.35,
        melting_point=600,
        youngs_modulus=70,
        yield_strength=250,
        thermal_expansion=21e-6,
    ),
}

# VED process windows [J/mm³]: (lof_min, keyhole_max)
VED_WINDOWS = {
    'Ti6Al4V': (50, 120),
    '316L':    (45, 110),
    'AlSi10Mg': (35, 90),
}


@dataclass
class ProcessParameters:
    laser_power: float       # W
    scan_speed: float        # mm/s
    layer_thickness: float   # μm
    hatch_spacing: float     # μm
    beam_diameter: float     # μm
    material: str
    num_layers: int
    part_size: Tuple[float, float]  # (width_mm, length_mm)
    scan_strategy: str       # 'bidirectional' | 'unidirectional' | 'island'
    preheating_temp: float   # °C


class LPBFSimulator:
    def __init__(self, params: ProcessParameters):
        self.params = params
        self.material = MATERIALS[params.material]
        self.results: List[Dict] = []

        self.thermal_diffusivity = (
            self.material.thermal_conductivity
            / (self.material.density * self.material.specific_heat)
        )  # m²/s

        # Volume Energy Density [J/mm³]
        self.ved = params.laser_power / (
            params.scan_speed
            * params.hatch_spacing * 1e-3
            * params.layer_thickness * 1e-3
        )

        self.effective_power = params.laser_power * self.material.absorptivity

    # ------------------------------------------------------------------
    # Thermal field
    # ------------------------------------------------------------------

    def rosenthal_temperature(
        self, x: np.ndarray, y: np.ndarray, z: float = 0.0
    ) -> np.ndarray:
        """Rosenthal quasi-steady moving heat source.
        x, y, z must be in **metres**; returns temperature in °C.
        """
        P = self.effective_power                    # W
        k = self.material.thermal_conductivity      # W/(m·K)
        v = self.params.scan_speed * 1e-3           # m/s
        alpha = self.thermal_diffusivity            # m²/s
        T0 = self.params.preheating_temp

        r = np.sqrt(x**2 + y**2 + z**2)
        r = np.maximum(r, 1e-9)

        T = T0 + (P / (2.0 * np.pi * k)) * np.exp(-v * (r + x) / (2.0 * alpha)) / r
        return np.clip(T, T0, 6000.0)

    # ------------------------------------------------------------------
    # Melt pool geometry (simplified Eagar-Tsai scaling)
    # ------------------------------------------------------------------

    def compute_melt_pool(self) -> Dict:
        P = self.effective_power
        v = self.params.scan_speed * 1e-3
        k = self.material.thermal_conductivity
        alpha = self.thermal_diffusivity
        r_beam = self.params.beam_diameter * 1e-6 / 2.0
        dT = self.material.melting_point - self.params.preheating_temp

        Pe = v * r_beam / (2.0 * alpha)
        Q_star = P / (np.pi * k * r_beam * dT + 1e-12)

        width_um = self.params.beam_diameter * float(np.sqrt(max(Q_star, 0.01))) * (1 + 0.1 * Pe)
        depth_um = width_um * (0.3 + 0.2 * np.exp(-Pe / 2.0))
        length_um = width_um * (1.5 + Pe * 0.8)

        width_um = float(np.clip(width_um, self.params.beam_diameter * 0.5,
                                 self.params.beam_diameter * 5.0))
        depth_um = float(np.clip(depth_um, self.params.layer_thickness * 0.5,
                                 self.params.layer_thickness * 3.0))
        length_um = float(np.clip(length_um, width_um, width_um * 5.0))

        return {
            'width_um': width_um,
            'depth_um': depth_um,
            'length_um': length_um,
            'aspect_ratio': depth_um / (width_um + 1e-9),
        }

    # ------------------------------------------------------------------
    # Porosity
    # ------------------------------------------------------------------

    def compute_porosity(self) -> Dict:
        ved = self.ved
        lof_min, kh_max = VED_WINDOWS[self.params.material]

        lof = 0.15 * (1 - ved / lof_min) ** 2 if ved < lof_min else 0.001
        kh = 0.08 * ((ved - kh_max) / kh_max) ** 1.5 if ved > kh_max else 0.0005
        gas = 0.001 + np.random.uniform(0, 0.002)

        total = float(np.clip(lof + kh + gas, 0, 0.30))
        lof = float(np.clip(lof, 0, 0.20))
        kh = float(np.clip(kh, 0, 0.15))
        gas = float(gas)

        if lof > kh:
            dominant = 'Lack of Fusion (irregular)'
        elif kh > 0.01:
            dominant = 'Keyhole (spherical)'
        else:
            dominant = 'Gas (spherical, minimal)'

        return {
            'total_porosity': total,
            'lof_porosity': lof,
            'keyhole_porosity': kh,
            'gas_porosity': gas,
            'relative_density': max(0.0, 1.0 - total),
            'dominant_type': dominant,
            'ved': float(ved),
        }

    # ------------------------------------------------------------------
    # Residual stress (thermal gradient mechanism)
    # ------------------------------------------------------------------

    def compute_residual_stress(self, layer_num: int) -> Dict:
        E = self.material.youngs_modulus * 1e9
        alpha_th = self.material.thermal_expansion
        dT_dz = (self.material.melting_point - self.params.preheating_temp) / (
            self.params.layer_thickness * 1e-6 + 1e-12
        )

        sigma_base = E * alpha_th * dT_dz * (self.params.layer_thickness * 1e-6) / 3.0

        layer_factor = min(1.5, 1.0 + 0.02 * layer_num)
        speed_factor = (self.params.scan_speed / 1000.0) ** 0.3
        power_factor = (self.params.laser_power / 200.0) ** 0.5

        sigma_max = sigma_base * layer_factor * speed_factor * power_factor
        sigma_vm = sigma_max * 0.85
        ys = self.material.yield_strength * 1e6

        return {
            'max_stress_MPa': float(sigma_max / 1e6),
            'von_mises_MPa': float(sigma_vm / 1e6),
            'yield_strength_MPa': float(self.material.yield_strength),
            'yield_exceeded': bool(sigma_vm > ys),
            'thermal_gradient_Kpm': float(dT_dz),
        }

    # ------------------------------------------------------------------
    # Secondary outputs
    # ------------------------------------------------------------------

    def compute_surface_roughness(self, melt_pool: Dict) -> float:
        balling = (self.params.scan_speed / 1000.0) / (self.params.laser_power / 200.0 + 1e-9)
        staircase = self.params.layer_thickness / 4.0
        ripple = self.params.hatch_spacing / (melt_pool['width_um'] + 1e-9) * 3.0
        ripple = min(ripple, 15.0)
        return float(np.clip(staircase * 0.4 + ripple * 0.6 + balling * 2.0, 1.0, 25.0))

    def compute_microhardness(self, porosity: Dict) -> float:
        base = {'Ti6Al4V': 380, '316L': 220, 'AlSi10Mg': 120}[self.params.material]
        cooling = 1.0 + 0.1 * np.log(self.params.scan_speed / 500.0 + 1.0)
        return float(base * cooling * porosity['relative_density'])

    # ------------------------------------------------------------------
    # Layer image synthesis
    # ------------------------------------------------------------------

    def generate_layer_image(
        self,
        layer_num: int,
        melt_pool: Dict,
        porosity: Dict,
        stress: Dict,
    ) -> np.ndarray:
        """Returns an (128, 128, 3) float32 RGB image of the printed layer."""
        SIZE = 128
        img = np.full((SIZE, SIZE, 3), 0.15, dtype=np.float32)

        hatch_mm = self.params.hatch_spacing / 1000.0
        n_tracks = max(1, min(30, int(self.params.part_size[0] / hatch_mm)))
        tp = SIZE / n_tracks

        np.random.seed(layer_num * 42 + 7)

        MAT_COLOR = {
            'Ti6Al4V': np.array([0.70, 0.70, 0.80]),
            '316L':    np.array([0.75, 0.72, 0.70]),
            'AlSi10Mg': np.array([0.85, 0.82, 0.75]),
        }[self.params.material]

        for i in range(n_tracks):
            xc = int((i + 0.5) * tp)
            if xc >= SIZE:
                continue
            tw = max(1, int(melt_pool['width_um'] / self.params.hatch_spacing * tp))
            tw = min(tw, int(tp * 1.5))

            y_iter = range(SIZE - 1, -1, -1) if (
                self.params.scan_strategy == 'bidirectional' and i % 2 == 1
            ) else range(SIZE)

            for y in y_iter:
                base_int = 0.50 + 0.20 * porosity['relative_density']
                noise = np.random.uniform(-0.04, 0.04)
                for dx in range(-(tw // 2), tw // 2 + 1):
                    px = xc + dx
                    if 0 <= px < SIZE:
                        dist = abs(dx) / (tw / 2.0 + 1.0)
                        intensity = (base_int + noise) * (1.0 - 0.3 * dist)
                        img[y, px] = MAT_COLOR * intensity

        # Defect pixels
        n_def = int(porosity['total_porosity'] * 500)
        for _ in range(n_def):
            px = np.random.randint(0, SIZE)
            py = np.random.randint(0, SIZE)
            ds = np.random.randint(1, 4)
            is_lof = porosity['dominant_type'].startswith('Lack')
            for dx in range(-ds, ds + 1):
                for dy in range(-ds, ds + 1):
                    if is_lof or dx ** 2 + dy ** 2 <= ds ** 2:
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < SIZE and 0 <= ny < SIZE:
                            img[ny, nx] = [0.05, 0.05, 0.05] if is_lof else [0.90, 0.90, 0.95]

        # Stress hot-spots
        if stress['yield_exceeded']:
            for _ in range(np.random.randint(3, 8)):
                hx = np.random.randint(10, SIZE - 10)
                hy = np.random.randint(10, SIZE - 10)
                for dx in range(-5, 6):
                    for dy in range(-5, 6):
                        if dx ** 2 + dy ** 2 <= 25:
                            nx, ny = hx + dx, hy + dy
                            if 0 <= nx < SIZE and 0 <= ny < SIZE:
                                img[ny, nx] = img[ny, nx] * 0.6 + np.array([0.8, 0.1, 0.1]) * 0.4

        img += np.random.normal(0, 0.015, img.shape).astype(np.float32)
        return np.clip(img, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Single-layer simulation
    # ------------------------------------------------------------------

    def simulate_layer(self, layer_num: int) -> Dict:
        melt_pool = self.compute_melt_pool()
        porosity = self.compute_porosity()
        stress = self.compute_residual_stress(layer_num)
        roughness = self.compute_surface_roughness(melt_pool)
        hardness = self.compute_microhardness(porosity)
        image = self.generate_layer_image(layer_num, melt_pool, porosity, stress)

        delamination_risk = float(np.clip(
            stress['von_mises_MPa'] / self.material.yield_strength
            * (1.0 - porosity['relative_density']) * 3.0,
            0.0, 1.0,
        ))
        cracking_prob = float(np.clip(
            max(0.0, stress['von_mises_MPa'] - self.material.yield_strength * 0.8)
            / (self.material.yield_strength * 0.2 + 1e-9)
            * (1.0 + porosity['total_porosity'] * 5.0),
            0.0, 1.0,
        ))

        quality = float(
            porosity['relative_density'] * 0.35
            + (1.0 - roughness / 25.0) * 0.20
            + (1.0 - delamination_risk) * 0.25
            + (1.0 - cracking_prob) * 0.20
        )
        max_throughput = (
            self.params.scan_speed
            * self.params.layer_thickness
            * self.params.hatch_spacing
        )
        productivity = float(np.clip(
            max_throughput / 12_000_000.0 * porosity['relative_density'],
            0.0, 1.0,
        ))

        return {
            'layer_num': layer_num,
            'parameters': {
                'laser_power': self.params.laser_power,
                'scan_speed': self.params.scan_speed,
                'layer_thickness': self.params.layer_thickness,
                'hatch_spacing': self.params.hatch_spacing,
                'beam_diameter': self.params.beam_diameter,
                'material': self.params.material,
                'scan_strategy': self.params.scan_strategy,
                'preheating_temp': self.params.preheating_temp,
                'ved': self.ved,
            },
            'melt_pool': melt_pool,
            'porosity': porosity,
            'stress': stress,
            'surface_roughness_um': roughness,
            'microhardness_HV': hardness,
            'delamination_risk': delamination_risk,
            'cracking_probability': cracking_prob,
            'quality_score': float(np.clip(quality, 0.0, 1.0)),
            'productivity_score': float(np.clip(productivity, 0.0, 1.0)),
            'image': image,
        }

    # ------------------------------------------------------------------
    # Full build simulation
    # ------------------------------------------------------------------

    def run_simulation(self, progress_callback=None) -> List[Dict]:
        self.results = []
        for layer in range(self.params.num_layers):
            result = self.simulate_layer(layer)
            self.results.append(result)
            if progress_callback:
                progress_callback(layer + 1, self.params.num_layers, result)
        return self.results

    def get_summary(self) -> Dict:
        if not self.results:
            return {}
        qualities = [r['quality_score'] for r in self.results]
        prods = [r['productivity_score'] for r in self.results]
        poros = [r['porosity']['total_porosity'] for r in self.results]
        stresses = [r['stress']['von_mises_MPa'] for r in self.results]

        return {
            'num_layers': len(self.results),
            'avg_quality': float(np.mean(qualities)),
            'avg_productivity': float(np.mean(prods)),
            'avg_porosity': float(np.mean(poros)),
            'max_stress_MPa': float(np.max(stresses)),
            'avg_stress_MPa': float(np.mean(stresses)),
            'relative_density': float(1.0 - np.mean(poros)),
            'yield_exceeded_layers': sum(1 for r in self.results if r['stress']['yield_exceeded']),
            'process_regime': self._classify_regime(),
            'overall_assessment': self._assess_overall(np.mean(qualities)),
        }

    def _classify_regime(self) -> str:
        lof_min, kh_max = VED_WINDOWS[self.params.material]
        if self.ved < lof_min:
            return 'Lack of Fusion'
        if self.ved > kh_max:
            return 'Keyhole'
        return 'Conduction / Optimal'

    @staticmethod
    def _assess_overall(avg_quality: float) -> str:
        if avg_quality >= 0.85:
            return 'Excellent'
        if avg_quality >= 0.70:
            return 'Good'
        if avg_quality >= 0.55:
            return 'Fair'
        return 'Poor'
