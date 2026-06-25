"""Fase 3 — Experimento titular y chequeo de potencia de real-vs-random.

Modos (env TIT_MODE):
  - "synth_power" (Adición 1): en sintético POSITIVO (A_pep real presente), ¿dual(A_pep real)
    supera SIGNIFICATIVAMENTE a dual(A_pep aleatoria ensemble)? Valida que real-vs-random tiene
    potencia antes del dato real.
  - "real": titular en el atlas. anatómico (descriptivo) + dual(real) vs dual(aleatoria ensemble) = H1.
Objetivo amplitud+signo (temporal descartado). Métricas: amp-significativos, AUC signo, inhib_recall.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.graph import ConnectomeGraph  # noqa: E402
from src.train.mvp import StimSpec, pair_split, init_w_chem_from_prior  # noqa: E402
from src.train import titular as T  # noqa: E402
from src.eval.null_models import sparsify_by_weight  # noqa: E402

PROC = ROOT / "data" / "processed"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODE = os.environ.get("TIT_MODE", "synth_power")
N = int(os.environ.get("TIT_N", "50"))
NSTEPS = int(os.environ.get("TIT_NSTEPS", "1800"))
SEEDS = int(os.environ.get("TIT_SEEDS", "5"))
NRAND = int(os.environ.get("TIT_NRAND", "5"))
# Opción 2 (sensibilidad): A_pep DISPERSA para un test real-vs-random no degenerado.
PEP_DENSITY = float(os.environ.get("TIT_PEP_DENSITY", "0.12"))   # synth: densidad de generación
APEP_DENSITY = os.environ.get("TIT_APEP_DENSITY", "")            # real: '' = mid completa; p.ej. '0.03'
SESOI = float(os.environ.get("TIT_SESOI", "0.05"))               # margen de equivalencia (TOST) pre-registrado


def run_synth_power():
    from src.synth.generator import SyntheticConfig, build_worm
    cfg = SyntheticConfig(seed=0, n_neurons=N, n_steps=60, pep_scale=0.6, chem_bias=0.5,
                          density_chem=0.12, density_gap=0.06, density_pep=PEP_DENSITY, tau_pep=1.5)
    worm = build_worm(cfg)
    stim = StimSpec(n_steps=cfg.n_steps, onset=cfg.stim_onset, duration=cfg.stim_duration,
                    dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep, tau_ca=cfg.tau_ca, alpha=cfg.alpha)
    amp, category = T.make_synth_dual_target(worm, stim)
    print(f"[synth_power] N={N} significativos={int((category==1).sum())} n_random={NRAND}")
    splits = [pair_split(category, test_frac=0.2, seed=s) for s in range(SEEDS)]
    res = T.run_titular(worm.graph, amp, category, splits, stim, include_anat=False,
                        n_random=NRAND, n_steps=NSTEPS, device=DEVICE,
                        checkpoint_path=str(PROC / "titular_synth_power_ckpt.json"))
    return res


def run_real():
    import pandas as pd
    reg = pd.read_parquet(PROC / "neuron_registry.parquet")
    a_chem = torch.from_numpy(np.load(PROC / "A_chem.npy")).float()
    a_gap = torch.from_numpy(np.load(PROC / "A_gap.npy")).float()
    if APEP_DENSITY:   # opción 2: A_pep dispersa (enlaces más fuertes) -> test no degenerado
        w = np.load(PROC / "A_pep_weight_mid.npy")
        a_pep = torch.from_numpy(sparsify_by_weight(w, float(APEP_DENSITY))).bool()
        print(f"[real] A_pep DISPERSA densidad={APEP_DENSITY} aristas={int(a_pep.sum())} "
              f"(mid completa={int((np.load(PROC/'A_pep_mask_mid.npy')>0).sum())})")
    else:
        a_pep = torch.from_numpy(np.load(PROC / "A_pep_mask_mid.npy")).bool()
    sign_prior = torch.from_numpy(np.load(PROC / "sign_prior.npy")).long()
    tgt = np.load(PROC / "atlas_target.npz")
    amp = torch.from_numpy(tgt["amplitude"]).float()
    cat = torch.from_numpy(tgt["category"]).long()
    nan_amp = ~torch.isfinite(amp); cat[nan_amp] = 0; amp = torch.nan_to_num(amp, nan=0.0)
    graph = ConnectomeGraph(a_chem=(a_chem > 0), a_gap=(a_gap > 0), a_pep=a_pep, sign_prior=sign_prior)
    stim = StimSpec()
    w_init = init_w_chem_from_prior(a_chem, sign_prior)
    print(f"[real] N={graph.n} significativos={int((cat==1).sum())} n_random={NRAND}")
    splits = [pair_split(cat, test_frac=0.2, seed=s) for s in range(SEEDS)]
    res = T.run_titular(graph, amp, cat, splits, stim, w_chem_init=w_init, include_anat=True,
                        n_random=NRAND, n_steps=NSTEPS, device=DEVICE,
                        checkpoint_path=str(PROC / "titular_real_ckpt.json"), sesoi=SESOI)
    return res


def main():
    print(f"device={DEVICE} mode={MODE} n_steps={NSTEPS} seeds={SEEDS}")
    res = run_synth_power() if MODE == "synth_power" else run_real()
    (PROC / f"titular_{MODE}.json").write_text(json.dumps(res, indent=2, default=str))
    h1 = res["H1_real_vs_random"]
    print("\n===== H1: real vs random (estructura biológica vs aleatoria, mismo grado dirigido) =====")
    print(f"  {h1['metric']}: dual_real - media(random) = {h1['real_minus_random_mean']:+.4f} "
          f"(n={h1['n']}, ttest_p={h1.get('ttest_p', float('nan')):.4f}, wilcoxon_p={h1.get('wilcoxon_p', float('nan')):.4f})")
    if h1.get("bootstrap_ci95"):
        lo, hi = h1["bootstrap_ci95"]
        print(f"  CI95 bootstrap del Δ = [{lo:+.4f}, {hi:+.4f}]")
    if h1.get("tost"):
        t = h1["tost"]
        verdict = "EQUIVALENCIA establecida" if t["equivalence"] else "equivalencia NO establecida"
        print(f"  TOST (±{t['sesoi']}): tost_p={t['tost_p']:.4f}  →  {verdict} "
              f"(p_lower={t['p_lower']:.4f}, p_upper={t['p_upper']:.4f})")
    if res.get("descriptive_anat_vs_dual"):
        d = res["descriptive_anat_vs_dual"]
        print(f"  [descriptivo] dual_real - anatomico = {d['dual_minus_anat']:+.4f} (n={d['n']})")
    print("\ntabla (media+/-std):")
    for name, d in res["table"].items():
        print(f"  {name:18s} amp_sig={d['amp_corr_significant'][0]:.3f}±{d['amp_corr_significant'][1]:.2f} "
              f"sign_auc={d['sign_auc'][0]:.3f} inhib_recall={d['inhib_recall'][0]:.3f}")
    print(f"\nGuardado: {PROC/('titular_'+MODE+'.json')}")


if __name__ == "__main__":
    main()
