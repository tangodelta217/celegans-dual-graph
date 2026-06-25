"""Fase 3 — CONTROLES sintéticos de POTENCIA y ESPECIFICIDAD (prerrequisito del titular).

Antes de confiar en un nulo real hay que demostrar que el pipeline DETECTA un efecto peptidérgico
conocido y NO inventa uno donde no lo hay:
  - POSITIVO: datos sintéticos CON contribución peptidérgica real (régimen realista: escasez,
    desbalance, escala temporal lenta del canal pep). El DUAL debe SUPERAR al anatómico.
  - NEGATIVO: datos SIN péptidos. El dual NO debe superar al anatómico (sin falsos positivos).
Objetivo = amplitud + signo + escala temporal; ≥semillas; test pareado (mismos splits).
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
from src.synth.generator import SyntheticConfig, build_worm  # noqa: E402
from src.synth.recovery_statistic import _true_model  # noqa: E402
from src.model.response import build_atlas_stimulus, response_statistic_temporal  # noqa: E402
from src.train.mvp import StimSpec, pair_split, init_w_chem_from_prior  # noqa: E402
from src.train.dual import compare_anat_dual  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

set_seed(0)   # higiene: estado RNG global fijo al inicio (build_worm reseedea, pero por si acaso)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = int(os.environ.get("PC_N", "50"))
NSTEPS = int(os.environ.get("PC_NSTEPS", "1800"))
SEEDS = int(os.environ.get("PC_SEEDS", "5"))
TAUPEP = float(os.environ.get("PC_TAUPEP", "1.5"))    # CANONICO: 1.5 = rapido (extrasinaptico, reencuadre acto 2)
LAMTEMP = float(os.environ.get("PC_LAMTEMP", "0.0"))  # CANONICO: 0 = test ESTRUCTURAL (amplitud/signo, sin temporal)


def make_dual_target(worm, stim, c_frac=0.30, sig_quantile=0.95, seed=0):
    """Objetivo sintético (amp+tau+categoría) desde el modelo VERDADERO (response_statistic_temporal)."""
    cfg = worm.config
    use_pep = cfg.pep_scale > 0
    gen = _true_model(worm)
    gen.use_peptidergic = use_pep   # dual si hay péptidos (verdad de campo)
    u = build_atlas_stimulus(cfg.n_neurons, cfg.n_steps, cfg.stim_onset, cfg.stim_duration, cfg.stim_amplitude)
    with torch.no_grad():
        amp, tau = response_statistic_temporal(gen, u, stim.window, stim.dt)
    n = cfg.n_neurons
    off = ~torch.eye(n, dtype=torch.bool)
    absA = amp.abs()
    g = torch.Generator().manual_seed(seed)
    not_meas = (torch.rand(n, n, generator=g) < c_frac) & off
    meas = off & ~not_meas
    sig_thr = torch.quantile(absA[meas], sig_quantile)
    a = meas & (absA >= sig_thr)
    rest = meas & ~a
    b1 = rest & (absA < torch.quantile(absA[rest], 0.5))
    b2 = rest & ~b1
    category = torch.zeros(n, n, dtype=torch.long)
    category[a], category[b1], category[b2] = 1, 2, 3
    tau_tgt = torch.where(a, tau, torch.full_like(tau, float("nan")))
    imb = dict(a=int(a.sum()), a_excit=int((amp[a] > 0).sum()), a_inhib=int((amp[a] < 0).sum()),
               frac_zero=float(((b1 | b2).sum()) / meas.sum()),
               tau_a_median=float(tau[a].median()), pep_contrib=worm.meta["peptidergic_contribution"])
    return amp, tau_tgt, category, imb


def run_control(label, pep_scale):
    cfg = SyntheticConfig(seed=0, n_neurons=N, n_steps=60, pep_scale=pep_scale, chem_bias=0.5,
                          density_chem=0.12, density_gap=0.06, density_pep=0.12, tau_pep=TAUPEP)
    worm = build_worm(cfg)
    stim = StimSpec(n_steps=cfg.n_steps, onset=cfg.stim_onset, duration=cfg.stim_duration,
                    dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep, tau_ca=cfg.tau_ca, alpha=cfg.alpha)
    amp, tau_tgt, category, imb = make_dual_target(worm, stim)
    print(f"[{label}] pep_scale={pep_scale} tau_pep={TAUPEP} lam_temp={LAMTEMP} imbalance={imb}")
    splits = [pair_split(category, test_frac=0.2, seed=s) for s in range(SEEDS)]
    res = compare_anat_dual(worm.graph, amp, tau_tgt, category, splits, stim,
                            w_chem_init=None, lam_temp=LAMTEMP, lam_l1=1e-3, n_steps=NSTEPS,
                            device=DEVICE, a_chem=worm.graph.a_chem.float())
    print(f"[{label}] paired (dual - anat):")
    for met, pt in res["paired"].items():
        print(f"   {met:22s} dual={pt['dual_mean']:.3f} anat={pt['anat_mean']:.3f} "
              f"diff={pt['mean_diff_dual_minus_anat']:+.3f} ttest_p={pt.get('ttest_rel_p', float('nan')):.4f}")
    return {"label": label, "pep_scale": pep_scale, "imbalance": imb, "paired": res["paired"]}


def main():
    print(f"device={DEVICE} N={N} n_steps={NSTEPS} seeds={SEEDS}")
    out = {}
    out["positive"] = run_control("POSITIVO (con péptidos)", pep_scale=0.6)
    out["negative"] = run_control("NEGATIVO (sin péptidos)", pep_scale=0.0)
    (ROOT / "data" / "processed" / "power_controls.json").write_text(json.dumps(out, indent=2, default=str))
    # veredicto
    pos = out["positive"]["paired"]; neg = out["negative"]["paired"]
    print("\n===== VEREDICTO (estructural: amp en pares INALÁMBRICOS A_pep & A_chem=0) =====")
    print("POSITIVO: el dual debe SUPERAR al anatómico (amp_wireless, amp_sig).")
    print("NEGATIVO: el dual NO debe superar al anatómico.")
    def line(tag, d, k):
        pt = d[k]
        return (f"  {tag} {k}: dual={pt['dual_mean']:.3f} anat={pt['anat_mean']:.3f} "
                f"diff={pt['mean_diff_dual_minus_anat']:+.3f} p={pt.get('ttest_rel_p', float('nan')):.4f}")
    for k in ("amp_corr_sig_wireless", "amp_corr_significant", "sign_auc"):
        print(line("POS", pos, k))
    for k in ("amp_corr_sig_wireless", "amp_corr_significant"):
        print(line("NEG", neg, k))


if __name__ == "__main__":
    main()
