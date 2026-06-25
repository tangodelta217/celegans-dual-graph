"""Triage A — Valor del prior estructural (conectoma QUÍMICO).

Pregunta VIRGEN (no es Fase 3): Fase 3 aleatorizó el overlay peptidérgico; aquí se aleatoriza el
esqueleto QUÍMICO (A_chem). ¿La topología química real predice el atlas por encima de un nulo de
mismo grado, manteniendo la CAPACIDAD constante? Aísla "topología específica" de "capacidad".

Diseño (pre-registro `thesis/preregistro_triage.md`, congelado):
  - real = máscara A_chem real; nulo = ensemble de 8 aleatorizaciones de grado de A_chem.
  - constante: A_gap real, sign_prior real, init = signo sobre la máscara (sin conteo), MVP anatómico.
  - curva de fidelidad CONFIRMATORIA (extremos 1.0 y 0.0 primero para leer GO/NO-GO temprano).
  - métrica primaria sign_auc, co-reportada amp_corr_significant; held-out por pares.
  - GO = real bate al nulo a f=1.0 con ΔAUC>=0.03 y CI95 bootstrap excluye 0 (monotonía confirmatoria).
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
from src.eval.metrics import atlas_prediction_metrics  # noqa: E402
from src.eval.null_models import degrade_mask  # noqa: E402
from src.model.graph import ConnectomeGraph  # noqa: E402
from src.train.mvp import StimSpec, init_w_chem_from_prior, pair_split, train_response_model  # noqa: E402

PROC = ROOT / "data" / "processed"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NSTEPS = int(os.environ.get("TRA_NSTEPS", "1800"))
SEEDS = int(os.environ.get("TRA_SEEDS", "10"))
RAND_SEED0 = 2000
CKPT = PROC / "triage_prior_ckpt.json"
# Extremos PRIMERO (1.0 real, 0.0 nulo) para leer el GO/NO-GO temprano; luego la curva confirmatoria.
FIDELITIES = [1.0, 0.0, 0.75, 0.5, 0.25]
N_RAND = {1.0: 1, 0.0: 8, 0.75: 5, 0.5: 5, 0.25: 5}   # real determinista; nulo f=0 = 8; resto confirmatorio
METRICS = ["sign_auc", "amp_corr_significant", "inhib_recall"]
_PRIMARY = "sign_auc"


def _load():
    a_chem = np.load(PROC / "A_chem.npy")
    a_gap = torch.from_numpy(np.load(PROC / "A_gap.npy")).float()
    sign_prior = torch.from_numpy(np.load(PROC / "sign_prior.npy")).long()
    tgt = np.load(PROC / "atlas_target.npz")
    amp = torch.from_numpy(tgt["amplitude"]).float()
    cat = torch.from_numpy(tgt["category"]).long()
    nan_amp = ~torch.isfinite(amp); cat[nan_amp] = 0; amp = torch.nan_to_num(amp, nan=0.0)
    return a_chem, a_gap, sign_prior, amp, cat


def _bootstrap_ci(adv, n_boot=10000, seed=12345):
    adv = adv[np.isfinite(adv)]
    if adv.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(adv, size=adv.size, replace=True).mean() for _ in range(n_boot)])
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main():
    from scipy import stats
    print(f"device={DEVICE} n_steps={NSTEPS} seeds={SEEDS} fidelities={FIDELITIES}", flush=True)
    a_chem_np, a_gap, sign_prior, amp, cat = _load()
    chem_mask_real = (a_chem_np > 0)
    a_gap_b = (a_gap > 0)
    # A_pep vacía: el triage testea SOLO el canal químico (use_peptidergic=False en el MVP).
    a_pep_empty = torch.zeros_like(a_gap_b)
    stim = StimSpec()
    splits = [pair_split(cat, test_frac=0.2, seed=s) for s in range(SEEDS)]
    print(f"N={chem_mask_real.shape[0]} aristas_chem={int(chem_mask_real.sum())} "
          f"significativos={int((cat==1).sum())}", flush=True)

    ckpt = json.loads(CKPT.read_text()) if CKPT.exists() else {}

    def fit_cached(key, mask_np, seed):
        if key in ckpt:
            return ckpt[key]
        mask = torch.from_numpy(mask_np)
        graph = ConnectomeGraph(a_chem=mask, a_gap=a_gap_b, a_pep=a_pep_empty, sign_prior=sign_prior)
        w_init = init_w_chem_from_prior(mask.float(), sign_prior, scale=0.3)   # signo sobre máscara, sin conteo
        _, r_pred, _ = train_response_model(graph, amp, cat, splits[seed]["train"], stim,
                                            w_chem_init=w_init, n_steps=NSTEPS, seed=seed, device=DEVICE)
        m = atlas_prediction_metrics(r_pred.cpu(), amp, cat, splits[seed]["test"])
        m = {k: m.get(k, float("nan")) for k in METRICS}
        ckpt[key] = m
        CKPT.write_text(json.dumps(ckpt, default=str))
        return m

    # tabla: por fidelidad, lista (semilla) de media-sobre-ensemble de cada métrica
    curve = {f: {k: [] for k in METRICS} for f in FIDELITIES}
    real_by_seed = {k: [] for k in METRICS}     # f=1.0
    null0_by_seed = {k: [] for k in METRICS}    # f=0.0 (media del ensemble)
    for f in FIDELITIES:
        nr = N_RAND[f]
        print(f"\n===== fidelidad f={f} (n_rand={nr}) =====", flush=True)
        for seed in range(SEEDS):
            ms = []
            for k in range(nr):
                if f >= 1.0:
                    mask = chem_mask_real
                else:
                    mask = degrade_mask(chem_mask_real, f, seed=RAND_SEED0 + k)
                key = f"{seed}:f{f}:k{k}"
                ms.append(fit_cached(key, mask, seed))
            mean_m = {k: float(np.nanmean([m.get(k, np.nan) for m in ms])) for k in METRICS}
            for k in METRICS:
                curve[f][k].append(mean_m[k])
            if f >= 1.0:
                for k in METRICS:
                    real_by_seed[k].append(ms[0].get(k, np.nan))
            if f == 0.0:
                for k in METRICS:
                    null0_by_seed[k].append(mean_m[k])
            print(f"  seed{seed}: " + " ".join(f"{k}={mean_m[k]:+.3f}" for k in METRICS), flush=True)

    # contraste pareado real(f=1) - media(nulo f=0), métrica primaria
    out = {"metric_primary": _PRIMARY, "n_seeds": SEEDS, "fidelities": FIDELITIES, "by_metric": {}}
    for k in METRICS:
        real = np.array(real_by_seed[k], float)
        null0 = np.array(null0_by_seed[k], float)
        adv = real - null0
        adv = adv[np.isfinite(adv)]
        rec = {
            "real_mean": float(np.nanmean(real)), "real_std": float(np.nanstd(real, ddof=1)),
            "null0_mean": float(np.nanmean(null0)), "null0_std": float(np.nanstd(null0, ddof=1)),
            "delta_real_minus_null": float(adv.mean()) if adv.size else float("nan"),
            "n": int(adv.size),
            "bootstrap_ci95": _bootstrap_ci(adv),
            "curve_mean": {str(f): float(np.nanmean(curve[f][k])) for f in FIDELITIES},
            "curve_std": {str(f): float(np.nanstd(curve[f][k], ddof=1)) for f in FIDELITIES},
        }
        if adv.size >= 2 and adv.std() > 0:
            rec["ttest_p"] = float(stats.ttest_1samp(adv, 0.0).pvalue)
            try:
                rec["wilcoxon_p"] = float(stats.wilcoxon(adv).pvalue)
            except Exception:
                rec["wilcoxon_p"] = float("nan")
        # varianza real vs nulo (Levene) -- bonus confirmatorio
        rr = real[np.isfinite(real)]; nn = null0[np.isfinite(null0)]
        if rr.size >= 2 and nn.size >= 2:
            try:
                rec["levene_p_real_vs_null"] = float(stats.levene(rr, nn).pvalue)
            except Exception:
                rec["levene_p_real_vs_null"] = float("nan")
        out["by_metric"][k] = rec

    (PROC / "triage_prior.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n===== TRIAGE A: valor del prior quimico (real vs nulo de grado, capacidad constante) =====")
    for k in METRICS:
        r = out["by_metric"][k]
        tag = " <-- PRIMARIA" if k == _PRIMARY else ""
        lo, hi = r["bootstrap_ci95"]
        go = "GO" if (r["delta_real_minus_null"] >= 0.03 and lo > 0) else "no-go"
        print(f"  {k}{tag}: real={r['real_mean']:.3f} null={r['null0_mean']:.3f} "
              f"Delta={r['delta_real_minus_null']:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] "
              f"ttest_p={r.get('ttest_p', float('nan')):.4f}  [{go} a delta=0.03]")
        print(f"      curva f=1.0..0.0: " + " ".join(
            f"{f}:{r['curve_mean'][str(f)]:.3f}" for f in FIDELITIES))
    print(f"\nGuardado: {PROC/'triage_prior.json'}", flush=True)


if __name__ == "__main__":
    main()
