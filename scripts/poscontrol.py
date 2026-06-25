"""Control POSITIVO del test real-vs-random (Fase 3 — hueco señalado por la auditoría).

La auditoría adversarial dejó una salvedad: el nulo real-vs-random (dual_real ≈ dual_random)
admite DOS lecturas que el dato no separa: (a) H0 sustantivo (la estructura específica de A_pep
aporta poco por encima del grado), o (b) el test carece de potencia. Para separarlas hace falta
un CONTROL POSITIVO del propio test: un régimen donde la estructura SÍ deba importar.

Diseño: barrer pep_scale (⇒ contribución peptidérgica pep_contrib de ~0.15 a ~1.0, calibrado)
sobre el sintético sparse (densidad 0.04, no degenerado). En cada nivel, ¿dual_real (A_pep real)
supera SIGNIFICATIVAMENTE a dual_random (A_pep barajada de mismo grado dirigido) en la métrica
discriminadora amp_corr_sig_wireless? Curva de potencia del test vs effect size:
  - Si a pep_contrib alto el test DETECTA (p<0.05) -> tiene potencia -> el nulo a efecto realista
    es H0 SUSTANTIVO (la estructura específica no importa por encima del grado).
  - Si NI con péptido dominante detecta -> LÍMITE OBSERVACIONAL del estadístico de respuesta.
No se tunea para forzar H1; sea cual sea la forma de la curva, ese es el hallazgo.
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
from src.train.mvp import StimSpec, pair_split  # noqa: E402
from src.train import titular as T  # noqa: E402

PROC = ROOT / "data" / "processed"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = int(os.environ.get("POS_N", "60"))
NSTEPS = int(os.environ.get("POS_NSTEPS", "1800"))
SEEDS = int(os.environ.get("POS_SEEDS", "6"))
NRAND = int(os.environ.get("POS_NRAND", "5"))
DENSITY = float(os.environ.get("POS_DENSITY", "0.04"))
# Ancla pep_scale=0 (Δ≈0 esperado) + resolución en el extremo bajo + punto de péptido dominante
# (mejora del diseño sugerida por la revisión adversarial: curva monótona real>random con CI).
LEVELS = [float(x) for x in os.environ.get("POS_LEVELS", "0.0,0.1,0.3,0.6,1.0,2.0").split(",")]


def _amp(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def _f(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and v == v else str(v)


def run_level(pep_scale: float) -> dict:
    cfg = SyntheticConfig(seed=0, n_neurons=N, n_steps=60, pep_scale=pep_scale, chem_bias=0.5,
                          density_chem=0.12, density_gap=0.06, density_pep=DENSITY, tau_pep=1.5)
    try:
        worm = build_worm(cfg)
    except RuntimeError as e:
        return {"pep_scale": pep_scale, "error": str(e)}
    stim = StimSpec(n_steps=cfg.n_steps, onset=cfg.stim_onset, duration=cfg.stim_duration,
                    dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep, tau_ca=cfg.tau_ca, alpha=cfg.alpha)
    amp, category = T.make_synth_dual_target(worm, stim)
    nsig = int((category == 1).sum())
    splits = [pair_split(category, test_frac=0.2, seed=s) for s in range(SEEDS)]
    ckpt = str(PROC / f"poscontrol_ps{pep_scale}_ckpt.json")
    res = T.run_titular(worm.graph, amp, category, splits, stim, include_anat=False,
                        n_random=NRAND, n_steps=NSTEPS, device=DEVICE, checkpoint_path=ckpt)
    h1, tbl = res["H1_real_vs_random"], res["table"]
    return {
        "pep_scale": pep_scale,
        "pep_contrib": float(worm.meta["peptidergic_contribution"]),
        "n_significant": nsig,
        "real_minus_random_mean": h1["real_minus_random_mean"],
        "n": h1["n"],
        "ttest_p": h1.get("ttest_p"),
        "wilcoxon_p": h1.get("wilcoxon_p"),
        "dual_real_amp": _amp(tbl.get("dual_real", {}).get("amp_corr_sig_wireless")),
        "dual_random_amp": _amp(tbl.get("dual_random_mean", {}).get("amp_corr_sig_wireless")),
    }


def main():
    print(f"device={DEVICE} levels={LEVELS} N={N} nsteps={NSTEPS} seeds={SEEDS} "
          f"nrand={NRAND} density={DENSITY}", flush=True)
    out = []
    for ps in LEVELS:
        print(f"\n===== pep_scale={ps} =====", flush=True)
        r = run_level(ps)
        out.append(r)
        if "error" in r:
            print(f"  [skip] régimen no finito: {r['error']}", flush=True)
            continue
        print(f"  pep_contrib={r['pep_contrib']:.3f} nsig={r['n_significant']} "
              f"real-random={_f(r['real_minus_random_mean'])} (n={r['n']}, ttest_p={_f(r['ttest_p'])}, "
              f"wilcoxon_p={_f(r['wilcoxon_p'])})", flush=True)
        print(f"  dual_real_amp={_f(r['dual_real_amp'])}  dual_random_amp={_f(r['dual_random_amp'])}",
              flush=True)
    (PROC / "poscontrol.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n===== CURVA DE POTENCIA (test real-vs-random vs effect size) =====", flush=True)
    print(f"{'pep_scale':>9} {'pep_contrib':>11} {'real-rand':>10} {'ttest_p':>9} {'sig?':>5}")
    for r in out:
        if "error" in r:
            print(f"{r['pep_scale']:>9} {'(no finito)':>11}")
            continue
        tp = r["ttest_p"]
        sig = "SI" if isinstance(tp, (int, float)) and tp == tp and tp < 0.05 else "no"
        print(f"{r['pep_scale']:>9} {r['pep_contrib']:>11.3f} "
              f"{_f(r['real_minus_random_mean']):>10} {_f(tp):>9} {sig:>5}")
    print(f"\nGuardado: {PROC/'poscontrol.json'}", flush=True)


if __name__ == "__main__":
    main()
