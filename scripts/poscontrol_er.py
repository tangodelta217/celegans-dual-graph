"""Diagnóstico de IDENTIFICABILIDAD (Fase 3) — control positivo con nulo Erdős–Rényi.

Desempate exigido por la revisión adversarial: el control positivo con nulo de GRADO
(`poscontrol.py`) salió PLANO (no detecta real-vs-random ni con péptido dominante,
pep_contrib~0.997, y sin monotonía). Eso admite dos lecturas que el nulo de grado no separa:
  (A) IDENTIFICABILIDAD: el readout de amplitud es degree-determined; el grado ya explica
      todo lo identificable -> la no-detección contra grado es SUSTANTIVA, no falta de potencia.
  (B) ARNÉS ROTO: el contraste no detecta porque algo está mal montado.

Este script repite EXACTAMENTE el mismo barrido pero contra un nulo MÁS DÉBIL (Erdős–Rényi de
misma densidad, grado NO preservado). Criterio PRE-FIJADO (antes de ver resultados):
  - real-vs-ER MONÓTONO y DETECTA (ttest_p<0.05 y Δ>0) a pep_scale>=0.6-1.0  -> el arnés SÍ
    detecta estructura cuando existe -> (A) IDENTIFICABILIDAD probada; la no-detección contra
    grado es sustantiva.
  - real-vs-ER también PLANO a pep dominante -> (B) ARNÉS ROTO, depurar antes de escribir.
No se tunea: sea cual sea la forma de la curva, ese es el hallazgo.

Mismo readout (amp_corr_sig_wireless), mismas semillas, mismo sintético sparse (densidad 0.04),
mismo pep_scale sweep, mismo n_random (ensemble 5), n_steps.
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
from src.eval.null_models import directed_erdos_renyi  # noqa: E402

PROC = ROOT / "data" / "processed"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = int(os.environ.get("POS_N", "60"))
NSTEPS = int(os.environ.get("POS_NSTEPS", "1800"))
SEEDS = int(os.environ.get("POS_SEEDS", "6"))
NRAND = int(os.environ.get("POS_NRAND", "5"))
DENSITY = float(os.environ.get("POS_DENSITY", "0.04"))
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
    ckpt = str(PROC / f"poscontrol_er_ps{pep_scale}_ckpt.json")
    res = T.run_titular(worm.graph, amp, category, splits, stim, include_anat=False,
                        n_random=NRAND, n_steps=NSTEPS, device=DEVICE, checkpoint_path=ckpt,
                        null_fn=directed_erdos_renyi)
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
    print(f"[ER null] device={DEVICE} levels={LEVELS} N={N} nsteps={NSTEPS} seeds={SEEDS} "
          f"nrand={NRAND} density={DENSITY}", flush=True)
    out = []
    for ps in LEVELS:
        print(f"\n===== pep_scale={ps} (nulo ER) =====", flush=True)
        r = run_level(ps)
        out.append(r)
        if "error" in r:
            print(f"  [skip] regimen no finito: {r['error']}", flush=True)
            continue
        print(f"  pep_contrib={r['pep_contrib']:.3f} nsig={r['n_significant']} "
              f"real-random={_f(r['real_minus_random_mean'])} (n={r['n']}, ttest_p={_f(r['ttest_p'])}, "
              f"wilcoxon_p={_f(r['wilcoxon_p'])})", flush=True)
        print(f"  dual_real_amp={_f(r['dual_real_amp'])}  dual_random_amp={_f(r['dual_random_amp'])}",
              flush=True)
    (PROC / "poscontrol_er.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n===== CURVA DE POTENCIA con nulo ER (desempate identificabilidad vs arnes roto) =====",
          flush=True)
    print(f"{'pep_scale':>9} {'pep_contrib':>11} {'real-rand':>10} {'ttest_p':>9} {'sig?':>5}")
    for r in out:
        if "error" in r:
            print(f"{r['pep_scale']:>9} {'(no finito)':>11}")
            continue
        tp = r["ttest_p"]
        sig = "SI" if isinstance(tp, (int, float)) and tp == tp and tp < 0.05 and r["real_minus_random_mean"] > 0 else "no"
        print(f"{r['pep_scale']:>9} {r['pep_contrib']:>11.3f} "
              f"{_f(r['real_minus_random_mean']):>10} {_f(tp):>9} {sig:>5}")
    print(f"\nGuardado: {PROC/'poscontrol_er.json'}", flush=True)


if __name__ == "__main__":
    main()
