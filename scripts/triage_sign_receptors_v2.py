"""Receptor-panel de E — CONTROL CORREGIDO (aleatorio muestreado de NO-receptores).

La primera corrida (`triage_sign_receptors.py`) comparó receptores vs aleatorio muestreado de TODOS
los genes — control mal especificado (incluye los propios receptores y genes correlacionados con tipo
celular), lección del nulo del ER. Aquí el control correcto: receptores vs panel aleatorio de igual
tamaño muestreado SOLO de los NO-receptores. Si la señal es específica de receptores, debe separarse
de un pool que EXCLUYE la clase hipotetizada.

Pre-registro `preregistro_triage.md` adenda 2026-06-23b. REGLA DE PARADA DURA: UNA corrida.
  - GO MECANÍSTICO = receptores > aleatorio-no-receptores, Δ>0 y t-test p<0.05 -> titular mecanístico.
  - NO-GO = sigue p≈0.06 -> molecular-global es la verdad; fijar y reestructurar sin más variantes.
Misma n=20, mismo split por neurona by_j que el desempate de E.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.triage_sign_receptors import (  # noqa: E402
    _auc_for_features, _bootstrap_ci, _expression, _is_receptor)

PROC = ROOT / "data" / "processed"
SEEDS = 20
TEST_FRAC_NEURONS = 0.2
N_RANDOM_PANELS = 10


def main():
    from scipy import stats
    from sklearn.metrics import roc_auc_score

    registry = pd.read_parquet(PROC / "neuron_registry.parquet")
    sign_prior = np.load(PROC / "sign_prior.npy").astype(float)
    tgt = np.load(PROC / "atlas_target.npz")
    sign = tgt["sign"]
    cat = torch.from_numpy(tgt["category"]).long()
    n = cat.shape[0]
    Xexpr, genes = _expression(registry)
    rec_cols = np.array([i for i, g in enumerate(genes) if _is_receptor(g)])
    nonrec_pool = np.array([i for i, g in enumerate(genes) if not _is_receptor(g)])
    n_rec = len(rec_cols)
    print(f"N={n} genes={len(genes)} receptores={n_rec} no_receptores={len(nonrec_pool)} "
          f"(control aleatorio muestrea SOLO de no-receptores)", flush=True)

    sig_known = (cat.numpy() == 1) & np.isin(sign, [-1, 1])
    ii, jj = np.where(sig_known)
    y = (sign[sig_known] > 0).astype(int)
    pre_sign = sign_prior[ii]

    rng_panels = np.random.default_rng(888)
    random_panels = [rng_panels.choice(nonrec_pool, size=n_rec, replace=False) for _ in range(N_RANDOM_PANELS)]

    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000 + seed)   # MISMA particion by_j que el desempate
        perm = rng.permutation(n)
        test_neurons = set(perm[:max(1, int(round(TEST_FRAC_NEURONS * n)))].tolist())
        in_test_j = np.array([j in test_neurons for j in jj])
        te = in_test_j; tr = ~in_test_j
        if y[te].sum() < 1 or (1 - y[te]).sum() < 1 or y[tr].sum() < 1 or (1 - y[tr]).sum() < 1:
            continue
        auc_rec = _auc_for_features(rec_cols, ii, jj, y, pre_sign, Xexpr, tr, te)
        auc_rand = [_auc_for_features(p, ii, jj, y, pre_sign, Xexpr, tr, te) for p in random_panels]
        rows.append({"seed": seed, "auc_receptors": auc_rec,
                     "auc_random_nonrec_mean": float(np.mean(auc_rand)),
                     "delta_clean": float(auc_rec - np.mean(auc_rand))})
        print(f"  seed{seed}: recept={auc_rec:.3f} rand_noRec={np.mean(auc_rand):.3f} "
              f"Δ={auc_rec-np.mean(auc_rand):+.3f}", flush=True)

    rec = np.array([r["auc_receptors"] for r in rows])
    rnd = np.array([r["auc_random_nonrec_mean"] for r in rows])
    dm = rec - rnd
    out = {
        "n_seeds_used": len(rows), "n_receptor_panel": int(n_rec), "n_nonreceptor_pool": int(len(nonrec_pool)),
        "auc_receptors_mean": float(rec.mean()), "auc_random_nonrec_mean": float(rnd.mean()),
        "delta_clean_mean": float(dm.mean()), "delta_clean_ci95": _bootstrap_ci(dm),
        "per_seed": rows,
    }
    if dm.size >= 2 and dm.std() > 0:
        out["delta_clean_ttest_p"] = float(stats.ttest_1samp(dm, 0.0).pvalue)
        try:
            out["delta_clean_wilcoxon_p"] = float(stats.wilcoxon(dm).pvalue)
        except Exception:
            out["delta_clean_wilcoxon_p"] = float("nan")
    (PROC / "triage_sign_receptors_v2.json").write_text(json.dumps(out, indent=2, default=str))

    lo, hi = out["delta_clean_ci95"]
    p = out.get("delta_clean_ttest_p", float("nan"))
    go = (p < 0.05 and out["delta_clean_mean"] > 0)
    print("\n===== RECEPTOR-PANEL v2: control CORREGIDO (aleatorio = NO-receptores) =====")
    print(f"  AUC receptores({n_rec}) = {out['auc_receptors_mean']:.3f}")
    print(f"  AUC aleatorio-no-receptores({n_rec}) = {out['auc_random_nonrec_mean']:.3f}")
    print(f"  Δ_limpio = {out['delta_clean_mean']:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  "
          f"t-test p={p:.4f}  wilcoxon p={out.get('delta_clean_wilcoxon_p', float('nan')):.4f}")
    if go:
        print("  >>> GO MECANISTICO (separa limpio con control correcto) -> TITULAR MECANISTICO")
    else:
        print("  >>> NO-GO (sigue sin separar) -> TITULAR MOLECULAR-GLOBAL (regla de parada: fijar)")
    print(f"\nGuardado: {PROC/'triage_sign_receptors_v2.json'}", flush=True)


if __name__ == "__main__":
    main()
