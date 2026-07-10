"""
LPBF Additive Manufacturing AI Platform
Streamlit app: Simulation → Training → Prediction → Analytics
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import streamlit as st
from PIL import Image
import pandas as pd

from simulation.lpbf_simulator import LPBFSimulator, ProcessParameters, MATERIALS, VED_WINDOWS
from models.pinn import PINNModel
from models.cnn import LayerCNN
from models.fusion import FusionModel
from training.trainer import LPBFDataset, LPBFTrainer, _make_input

# ── Page setup ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LPBF AI Platform",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header{font-size:2.2rem;font-weight:700;color:#1f77b4}
.sub-header{font-size:1.3rem;font-weight:600;color:#2ca02c;margin-top:.8rem}
.kpi-box{background:#f0f4fa;border-radius:10px;padding:12px 16px;margin:4px}
.tag-good{color:#27ae60;font-weight:700}
.tag-fair{color:#f39c12;font-weight:700}
.tag-poor{color:#e74c3c;font-weight:700}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────

for key, default in [
    ('sim_results', None),
    ('all_results', []),
    ('trainer', None),
    ('trained', False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Helpers ───────────────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')


def init_trainer() -> LPBFTrainer:
    pinn  = PINNModel()
    cnn   = LayerCNN(feature_dim=64)
    fusion = FusionModel(pinn_dim=64, cnn_dim=64)
    trainer = LPBFTrainer(pinn, cnn, fusion, device=DEVICE)
    if os.path.exists(os.path.join(MODEL_DIR, 'pinn.pt')):
        try:
            trainer.load(MODEL_DIR)
            st.session_state.trained = True
        except Exception:
            pass
    return trainer


def quality_tag(q: float) -> str:
    if q >= 0.85: return '<span class="tag-good">Excellent</span>'
    if q >= 0.70: return '<span class="tag-good">Good</span>'
    if q >= 0.55: return '<span class="tag-fair">Fair</span>'
    return '<span class="tag-poor">Poor</span>'


def score_bar(label: str, val: float):
    color = '#27ae60' if val >= 0.75 else ('#f39c12' if val >= 0.5 else '#e74c3c')
    st.markdown(f"**{label}**: {val:.3f}")
    st.markdown(
        f'<div style="background:#ddd;border-radius:6px;height:14px">'
        f'<div style="width:{val*100:.1f}%;background:{color};height:14px;border-radius:6px"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Sidebar navigation ────────────────────────────────────────────────────────

st.sidebar.markdown("## 🔬 LPBF AI Platform")
st.sidebar.markdown(f"**Device**: `{DEVICE}`")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "⚙️ Simulation", "🧠 Training", "🔮 Prediction", "📊 Analytics"],
)

# ═════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠 Overview":
    st.markdown('<div class="main-header">🔬 LPBF Additive Manufacturing — AI Platform</div>',
                unsafe_allow_html=True)
    st.caption("Physics-Informed Neural Network · CNN Layer Analysis · Fusion Predictions")
    st.divider()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**🔵 PINN (Physics-Informed NN)**\n\n"
                "Trained with heat-equation physics loss.\n"
                "Predicts temperature field, residual stress, porosity from process parameters.")
    with c2:
        st.info("**🟢 CNN (Layer Image Analysis)**\n\n"
                "ResNet-style with spatial attention.\n"
                "Extracts visual defect features from per-layer images (porosity, balling, spatter).")
    with c3:
        st.info("**🔴 Fusion Model**\n\n"
                "Cross-attention over PINN + CNN features.\n"
                "Final Quality score · Productivity score · Process regime · Uncertainty bounds.")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Workflow")
        st.markdown(
            "1. **⚙️ Simulation** — set laser/material parameters, run layer-by-layer physics sim\n"
            "2. **🧠 Training** — train PINN → CNN → Fusion on the generated data\n"
            "3. **🔮 Prediction** — enter any parameters, get instant quality & productivity forecast\n"
            "4. **📊 Analytics** — correlation maps, process-window plots, raw data table"
        )
    with col_b:
        st.markdown("### Supported Materials")
        for key, mat in MATERIALS.items():
            lof, kh = VED_WINDOWS[key]
            st.markdown(
                f"- **{mat.name}**: Tm={mat.melting_point}°C · "
                f"E={mat.youngs_modulus} GPa · VED window {lof}–{kh} J/mm³"
            )

# ═════════════════════════════════════════════════════════════════════════════
# SIMULATION
# ═════════════════════════════════════════════════════════════════════════════

elif page == "⚙️ Simulation":
    st.markdown('<div class="main-header">⚙️ LPBF Layer Simulation</div>', unsafe_allow_html=True)
    st.divider()

    col_in, col_out = st.columns([1, 2])

    with col_in:
        st.markdown("### Process Parameters")
        material     = st.selectbox("Material", list(MATERIALS.keys()))
        laser_power  = st.slider("Laser Power (W)",         50,  500,  200, 10)
        scan_speed   = st.slider("Scan Speed (mm/s)",       200, 3000, 1000, 50)
        layer_t      = st.slider("Layer Thickness (μm)",    10,  100,  30,  5)
        hatch        = st.slider("Hatch Spacing (μm)",      30,  200,  100, 5)
        beam_d       = st.slider("Beam Diameter (μm)",      30,  200,  80,  5)
        preheat      = st.slider("Preheating Temp (°C)",    20,  300,  25,  5)
        num_layers   = st.slider("Number of Layers",        3,   50,   10,  1)
        strategy     = st.selectbox("Scan Strategy",
                                    ["bidirectional", "unidirectional", "island"])
        pw = st.number_input("Part Width (mm)",  1.0, 50.0, 10.0, 0.5)
        pl = st.number_input("Part Length (mm)", 1.0, 50.0, 10.0, 0.5)

        ved = laser_power / (scan_speed * hatch * 1e-3 * layer_t * 1e-3)
        st.metric("Volume Energy Density", f"{ved:.1f} J/mm³")

        lof_min, kh_max = VED_WINDOWS[material]
        if ved < lof_min:
            st.warning(f"⚠️ VED < {lof_min} J/mm³ → Lack-of-Fusion risk")
        elif ved > kh_max:
            st.warning(f"⚠️ VED > {kh_max} J/mm³ → Keyhole risk")
        else:
            st.success(f"✅ VED in optimal window ({lof_min}–{kh_max} J/mm³)")

        run = st.button("▶️ Run Simulation", type="primary", use_container_width=True)

    with col_out:
        if run:
            params = ProcessParameters(
                laser_power=laser_power, scan_speed=scan_speed,
                layer_thickness=layer_t, hatch_spacing=hatch,
                beam_diameter=beam_d, material=material,
                num_layers=num_layers, part_size=(pw, pl),
                scan_strategy=strategy, preheating_temp=preheat,
            )
            sim = LPBFSimulator(params)
            pb  = st.progress(0)
            msg = st.empty()
            collected = []

            def _cb(layer, total, result):
                collected.append(result)
                pb.progress(layer / total)
                msg.text(
                    f"Layer {layer}/{total} | "
                    f"Quality {result['quality_score']:.3f} | "
                    f"Porosity {result['porosity']['total_porosity']*100:.2f}%"
                )

            sim.run_simulation(progress_callback=_cb)
            pb.progress(1.0)
            msg.success("✅ Simulation complete")

            st.session_state.sim_results = sim.results
            st.session_state.all_results.extend(sim.results)

        if st.session_state.sim_results:
            results = st.session_state.sim_results

            # Rebuild a temporary simulator for get_summary
            if results:
                p = results[0]['parameters']
                _params = ProcessParameters(
                    laser_power=p['laser_power'], scan_speed=p['scan_speed'],
                    layer_thickness=p['layer_thickness'], hatch_spacing=p['hatch_spacing'],
                    beam_diameter=p.get('beam_diameter', 80), material=p['material'],
                    num_layers=len(results), part_size=(10, 10),
                    scan_strategy=p.get('scan_strategy', 'bidirectional'),
                    preheating_temp=p.get('preheating_temp', 25),
                )
                _sim = LPBFSimulator(_params)
                _sim.results = results
                summary = _sim.get_summary()
            else:
                summary = {}

            st.markdown("### Summary")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Avg Quality",      f"{summary.get('avg_quality', 0):.3f}")
            mc2.metric("Avg Productivity", f"{summary.get('avg_productivity', 0):.3f}")
            mc3.metric("Relative Density", f"{summary.get('relative_density', 0)*100:.2f}%")
            mc4.metric("Max Stress",       f"{summary.get('max_stress_MPa', 0):.1f} MPa")

            rc1, rc2 = st.columns(2)
            rc1.metric("Process Regime",      summary.get('process_regime', '—'))
            rc2.metric("Overall Assessment",  summary.get('overall_assessment', '—'))

            # ── Layer images grid
            st.markdown("### Layer Images")
            n_show = min(len(results), 9)
            grid_cols = st.columns(3)
            for i in range(n_show):
                r = results[i]
                with grid_cols[i % 3]:
                    img_u8 = (r['image'] * 255).astype(np.uint8)
                    pil = Image.fromarray(img_u8).resize((200, 200), Image.NEAREST)
                    st.image(pil,
                             caption=f"Layer {r['layer_num']+1} | Q:{r['quality_score']:.2f}",
                             use_container_width=True)

            # ── Trend charts
            st.markdown("### Layer Trends")
            layers_x = [r['layer_num'] + 1 for r in results]
            fig, axes = plt.subplots(2, 2, figsize=(12, 7))
            fig.suptitle("Layer-by-Layer Results", fontweight='bold')

            axes[0, 0].plot(layers_x, [r['quality_score'] for r in results], 'b-o', ms=4)
            axes[0, 0].axhline(0.75, color='g', ls='--', lw=1, label='Good ≥0.75')
            axes[0, 0].set(title='Quality Score', ylabel='Score', ylim=(0, 1))
            axes[0, 0].legend(fontsize=8)

            axes[0, 1].plot(layers_x,
                            [r['porosity']['total_porosity'] * 100 for r in results], 'r-o', ms=4)
            axes[0, 1].set(title='Total Porosity', ylabel='%')

            mat_obj = MATERIALS[results[0]['parameters']['material']]
            axes[1, 0].plot(layers_x, [r['stress']['von_mises_MPa'] for r in results],
                            color='orange', marker='o', ms=4)
            axes[1, 0].axhline(mat_obj.yield_strength, color='r', ls='--', lw=1,
                               label=f'Yield {mat_obj.yield_strength} MPa')
            axes[1, 0].set(title='Von Mises Stress', ylabel='MPa')
            axes[1, 0].legend(fontsize=8)

            axes[1, 1].plot(layers_x, [r['surface_roughness_um'] for r in results],
                            color='purple', marker='o', ms=4)
            axes[1, 1].set(title='Surface Roughness Ra', ylabel='μm')

            for ax in axes.flat:
                ax.set_xlabel('Layer')
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ═════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🧠 Training":
    st.markdown('<div class="main-header">🧠 Model Training</div>', unsafe_allow_html=True)
    st.divider()

    n_available = len(st.session_state.all_results)
    if n_available < 5:
        st.warning("⚠️ Run at least one simulation first (⚙️ Simulation tab).")
        st.stop()

    st.success(f"✅ {n_available} layer results ready for training.")

    c1, c2 = st.columns(2)
    with c1:
        epochs     = st.slider("Total Epochs",      10, 200, 60, 10)
        batch_size = st.select_slider("Batch Size",  [8, 16, 32, 64], 16)
        pts        = st.slider("Points / Layer",     5,  100, 20, 5)
    with c2:
        st.markdown("**Model architecture**")
        st.markdown(
            "- **PINN**: 5-layer MLP (Tanh) · physics loss via autograd\n"
            "- **CNN**: ResNet-style 4-stage · spatial attention · GAP\n"
            "- **Fusion**: Cross-attention → MLP → Quality / Productivity / Defects / Regime / Uncertainty"
        )

    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        trainer = init_trainer()
        st.session_state.trainer = trainer

        dataset = LPBFDataset(st.session_state.all_results, pts_per_layer=pts)
        st.info(f"Dataset: {len(dataset)} samples · batch={batch_size} · epochs={epochs}")

        pb      = st.progress(0)
        status  = st.empty()
        chart_ph = st.empty()

        pinn_l, cnn_l, fus_l = [], [], []
        total_done = [0]
        total_all  = epochs

        def _cb(phase, ep, total_ep, loss):
            total_done[0] += 1
            pb.progress(min(total_done[0] / total_all, 1.0))
            status.text(f"[{phase.upper()}] {ep}/{total_ep} — loss {loss:.5f}")

            if phase == 'pinn':   pinn_l.append(loss)
            elif phase == 'cnn':  cnn_l.append(loss)
            else:                 fus_l.append(loss)

            if total_done[0] % 3 == 0 or total_done[0] == total_all:
                fig2, ax2 = plt.subplots(figsize=(9, 3))
                if pinn_l:
                    ax2.plot(range(1, len(pinn_l)+1), pinn_l, 'b-', lw=2, label='PINN')
                if cnn_l:
                    off = len(pinn_l)
                    ax2.plot(range(off+1, off+len(cnn_l)+1), cnn_l, 'g-', lw=2, label='CNN')
                if fus_l:
                    off = len(pinn_l) + len(cnn_l)
                    ax2.plot(range(off+1, off+len(fus_l)+1), fus_l, 'r-', lw=2, label='Fusion')
                ax2.set(xlabel='Epoch', ylabel='Loss', title='Training Loss')
                ax2.set_yscale('log'); ax2.legend(); ax2.grid(True, alpha=0.3)
                plt.tight_layout()
                chart_ph.pyplot(fig2)
                plt.close()

        history = trainer.train(
            dataset, epochs=epochs, batch_size=batch_size,
            progress_callback=_cb,
        )
        trainer.save(MODEL_DIR)
        st.session_state.trained = True
        st.success("✅ Training complete — models saved.")

        fc1, fc2, fc3 = st.columns(3)
        if history['pinn_loss']:
            fc1.metric("Final PINN Loss",   f"{history['pinn_loss'][-1]:.5f}")
        if history['cnn_loss']:
            fc2.metric("Final CNN Loss",    f"{history['cnn_loss'][-1]:.5f}")
        if history['fusion_loss']:
            fc3.metric("Final Fusion Loss", f"{history['fusion_loss'][-1]:.5f}")

# ═════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Prediction":
    st.markdown('<div class="main-header">🔮 Quality & Productivity Prediction</div>',
                unsafe_allow_html=True)
    st.divider()

    if not st.session_state.trained and not os.path.exists(os.path.join(MODEL_DIR, 'pinn.pt')):
        st.warning("⚠️ Models not trained yet — run Simulation + Training first.")
        st.stop()

    if st.session_state.trainer is None:
        st.session_state.trainer = init_trainer()
    trainer = st.session_state.trainer

    st.markdown("### Enter Parameters")
    pc1, pc2 = st.columns(2)
    with pc1:
        pm = st.selectbox("Material",            list(MATERIALS.keys()), key="pm")
        pp = st.slider("Laser Power (W)",         50,  500,  180, 10,  key="pp")
        pv = st.slider("Scan Speed (mm/s)",       200, 3000, 900, 50,  key="pv")
        pt = st.slider("Layer Thickness (μm)",    10,  100,  30,  5,   key="pt")
    with pc2:
        ph = st.slider("Hatch Spacing (μm)",      30,  200,  100, 5,   key="ph")
        pb2= st.slider("Beam Diameter (μm)",      30,  200,  80,  5,   key="pb2")
        ppre=st.slider("Preheating Temp (°C)",    20,  300,  25,  5,   key="ppre")
        pnl = st.slider("Number of Layers",       1,   100,  15,  1,   key="pnl")

    p_ved = pp / (pv * ph * 1e-3 * pt * 1e-3)
    st.metric("Computed VED", f"{p_ved:.1f} J/mm³")

    if st.button("🔮 Predict Quality & Productivity", type="primary", use_container_width=True):
        # Build input vector
        mid_layer = pnl // 2
        layer_n   = mid_layer / max(pnl, 1)
        params_dict = {
            'laser_power': pp, 'scan_speed': pv,
            'layer_thickness': pt, 'hatch_spacing': ph,
            'beam_diameter': pb2, 'preheating_temp': ppre,
            'ved': p_ved, 'layer_norm': layer_n,
        }
        inp = _make_input(
            {**params_dict, 'ved': p_ved},
            layer_norm=layer_n, x=0.5, y=0.5,
        )
        params_t = torch.FloatTensor(inp).unsqueeze(0)

        # Synthesise a representative mid-layer image
        _p = ProcessParameters(
            laser_power=pp, scan_speed=pv, layer_thickness=pt,
            hatch_spacing=ph, beam_diameter=pb2, material=pm,
            num_layers=pnl, part_size=(10, 10),
            scan_strategy='bidirectional', preheating_temp=ppre,
        )
        _sim = LPBFSimulator(_p)
        mid_r = _sim.simulate_layer(mid_layer)
        image_chw = mid_r['image'].transpose(2, 0, 1).astype(np.float32)
        image_t   = torch.FloatTensor(image_chw).unsqueeze(0)

        preds  = trainer.predict(params_t, image_t)
        fo     = preds['fusion']

        quality    = fo['quality'].item()
        productivity = fo['productivity'].item()
        defects    = fo['defects'].squeeze().tolist()
        regime_p   = fo['regime'].squeeze().tolist()
        uncert     = fo['uncertainty'].squeeze().tolist()

        # ── Scores
        st.divider()
        st.markdown("## Results")
        s1, s2, s3 = st.columns(3)

        with s1:
            score_bar("Quality Score", quality)
            st.markdown(f"Label: {quality_tag(quality)} | ±{uncert[0]:.3f}",
                        unsafe_allow_html=True)
        with s2:
            score_bar("Productivity Score", productivity)
            st.markdown(f"Label: {quality_tag(productivity)} | ±{uncert[1]:.3f}",
                        unsafe_allow_html=True)
        with s3:
            regime_names = ['Lack of Fusion', 'Optimal', 'Keyhole']
            dom = regime_names[int(np.argmax(regime_p))]
            st.markdown(f"**Process Regime**: {dom}")
            for rn, rp in zip(regime_names, regime_p):
                st.markdown(f"  - {rn}: {rp:.3f}")

        # ── Defects
        st.markdown("### Defect Probabilities")
        d_names = ['Porosity', 'LoF', 'Keyhole', 'Gas Pores', 'Cracking', 'Delamination']
        d_cols  = st.columns(6)
        for i, (dn, dv) in enumerate(zip(d_names, defects)):
            icon = "🔴" if dv > 0.5 else ("🟡" if dv > 0.25 else "🟢")
            with d_cols[i]:
                st.metric(dn, f"{dv:.3f}", delta=icon, delta_color="off")

        # ── Visuals
        v1, v2 = st.columns(2)

        with v1:
            st.markdown("### Synthesised Layer Image")
            pil = Image.fromarray((mid_r['image'] * 255).astype(np.uint8))
            st.image(pil.resize((300, 300), Image.NEAREST),
                     caption=f"Layer {mid_layer+1} (mid-build)")

        with v2:
            st.markdown("### Quality–Productivity Map")
            fig_qp, ax_qp = plt.subplots(figsize=(5, 5))
            ax_qp.scatter([quality], [productivity], s=300, c='red', zorder=5, label='Prediction')
            ell = Ellipse(
                xy=(quality, productivity),
                width=uncert[0] * 2, height=uncert[1] * 2,
                fill=False, edgecolor='red', linestyle='--', alpha=0.7,
            )
            ax_qp.add_patch(ell)
            ax_qp.axhspan(0.75, 1.0, alpha=0.08, color='green')
            ax_qp.axvspan(0.75, 1.0, alpha=0.08, color='blue')
            for txt, xy in [('IDEAL', (0.87, 0.87)), ('POOR', (0.25, 0.25))]:
                ax_qp.text(*xy, txt, ha='center', va='center', fontsize=11,
                           color='green' if txt == 'IDEAL' else 'red',
                           fontweight='bold', alpha=0.4)
            ax_qp.set(xlim=(0, 1), ylim=(0, 1),
                      xlabel='Quality', ylabel='Productivity',
                      title='Quality–Productivity Space')
            ax_qp.legend(); ax_qp.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_qp)
            plt.close()

        # ── Thermal field + porosity + stress
        st.markdown("### Physics Detail")
        pf1, pf2, pf3 = st.columns(3)

        # Thermal field (Rosenthal)
        with pf1:
            x_m = np.linspace(-0.5e-3, 1.5e-3, 80)
            y_m = np.linspace(-0.5e-3, 0.5e-3, 80)
            Xm, Ym = np.meshgrid(x_m, y_m)
            T = _sim.rosenthal_temperature(Xm, Ym)
            fig_t, ax_t = plt.subplots(figsize=(4, 3))
            im = ax_t.contourf(Xm * 1e3, Ym * 1e3, T, 20, cmap='hot')
            mp = MATERIALS[pm].melting_point
            ax_t.contour(Xm * 1e3, Ym * 1e3, T, levels=[mp],
                         colors='white', linewidths=1.5)
            plt.colorbar(im, ax=ax_t, label='T (°C)')
            ax_t.set(title='Thermal Field', xlabel='x (mm)', ylabel='y (mm)')
            plt.tight_layout(); st.pyplot(fig_t); plt.close()

        # Porosity pie
        with pf2:
            por = mid_r['porosity']
            vals = [max(por['lof_porosity'], 1e-6),
                    max(por['keyhole_porosity'], 1e-6),
                    max(por['gas_porosity'], 1e-6)]
            fig_p, ax_p = plt.subplots(figsize=(4, 3))
            ax_p.pie(vals,
                     labels=[f"LoF\n{vals[0]*100:.3f}%",
                              f"Keyhole\n{vals[1]*100:.3f}%",
                              f"Gas\n{vals[2]*100:.3f}%"],
                     colors=['#e74c3c', '#f39c12', '#3498db'],
                     autopct='%1.0f%%', startangle=90)
            ax_p.set_title(f'Porosity (total {por["total_porosity"]*100:.3f}%)')
            plt.tight_layout(); st.pyplot(fig_p); plt.close()

        # Stress build-up
        with pf3:
            st_vals = [_sim.compute_residual_stress(i)['von_mises_MPa']
                       for i in range(pnl)]
            ys = MATERIALS[pm].yield_strength
            fig_s, ax_s = plt.subplots(figsize=(4, 3))
            ax_s.fill_between(range(1, pnl+1), st_vals, alpha=0.3, color='orange')
            ax_s.plot(range(1, pnl+1), st_vals, 'o-', color='orange', ms=3)
            ax_s.axhline(ys, color='r', ls='--', lw=1, label=f'Yield {ys} MPa')
            ax_s.set(title='Residual Stress', xlabel='Layer', ylabel='MPa')
            ax_s.legend(fontsize=8); ax_s.grid(True, alpha=0.3)
            plt.tight_layout(); st.pyplot(fig_s); plt.close()

# ═════════════════════════════════════════════════════════════════════════════
# ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📊 Analytics":
    st.markdown('<div class="main-header">📊 Process Analytics</div>', unsafe_allow_html=True)
    st.divider()

    all_r = st.session_state.all_results
    if not all_r:
        st.info("Run some simulations first to populate analytics.")
        st.stop()

    rows = []
    for r in all_r:
        p = r['parameters']
        rows.append({
            'Laser Power (W)':     p['laser_power'],
            'Scan Speed (mm/s)':   p['scan_speed'],
            'Layer Thickness (μm)':p['layer_thickness'],
            'Hatch Spacing (μm)':  p['hatch_spacing'],
            'VED (J/mm³)':         p['ved'],
            'Layer':               r['layer_num'],
            'Quality':             r['quality_score'],
            'Productivity':        r['productivity_score'],
            'Porosity (%)':        r['porosity']['total_porosity'] * 100,
            'Density (%)':         r['porosity']['relative_density'] * 100,
            'Stress (MPa)':        r['stress']['von_mises_MPa'],
            'Roughness (μm)':      r['surface_roughness_um'],
            'Material':            p['material'],
        })
    df = pd.DataFrame(rows)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Layers",  len(df))
    k2.metric("Avg Quality",   f"{df['Quality'].mean():.3f}")
    k3.metric("Avg Density",   f"{df['Density (%)'].mean():.2f}%")
    k4.metric("Max Stress",    f"{df['Stress (MPa)'].max():.1f} MPa")

    # Correlation heatmap
    st.markdown("### Parameter Correlation Heatmap")
    num_cols = ['Laser Power (W)', 'Scan Speed (mm/s)', 'VED (J/mm³)',
                'Quality', 'Productivity', 'Porosity (%)',
                'Density (%)', 'Stress (MPa)', 'Roughness (μm)']
    corr = df[num_cols].corr()
    fig_c, ax_c = plt.subplots(figsize=(10, 7))
    im_c = ax_c.imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1)
    plt.colorbar(im_c, ax=ax_c)
    ax_c.set_xticks(range(len(num_cols))); ax_c.set_yticks(range(len(num_cols)))
    ax_c.set_xticklabels(num_cols, rotation=45, ha='right', fontsize=8)
    ax_c.set_yticklabels(num_cols, fontsize=8)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            v = corr.values[i, j]
            ax_c.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                      color='white' if abs(v) > 0.6 else 'black')
    ax_c.set_title('Correlation Matrix')
    plt.tight_layout(); st.pyplot(fig_c); plt.close()

    # VED process window
    st.markdown("### VED vs Quality — Process Window")
    fig_pw, ax_pw = plt.subplots(figsize=(9, 4))
    palette = {'Ti6Al4V': 'royalblue', '316L': 'tomato', 'AlSi10Mg': 'seagreen'}
    for mat, grp in df.groupby('Material'):
        ax_pw.scatter(grp['VED (J/mm³)'], grp['Quality'],
                      c=palette.get(mat, 'gray'), label=mat, alpha=0.6, s=40)
    ax_pw.axhline(0.75, color='green', ls='--', lw=1, label='Quality ≥ 0.75')
    ax_pw.set(xlabel='VED (J/mm³)', ylabel='Quality Score',
              title='Process Window: VED vs Quality')
    ax_pw.legend(); ax_pw.grid(True, alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_pw); plt.close()

    # Raw table
    st.markdown("### Raw Data")
    st.dataframe(df.round(4), use_container_width=True)
