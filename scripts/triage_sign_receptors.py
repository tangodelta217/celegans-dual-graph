"""Receptor-panel de E — ¿la señal de signo es de los RECEPTORES o de cualquier N genes?

E salió GO (la expresión postsináptica predice el signo, generaliza a neuronas nuevas). Esta prueba
decide el TITULAR del acto 3 (pre-registro `preregistro_triage.md`, adenda 2026-06-23):
  - vector completo (~3000 genes)   = referencia (GO ya establecido)
  - panel de receptores curados      = hipótesis mecanística
  - panel ALEATORIO de igual tamaño  = control (ensemble de 10) -> "¿receptores o N genes cualquiera?"
GO mecanístico = receptores > aleatorio significativo -> titular "los receptores predicen el signo".
NO-GO = receptores ≈ aleatorio -> titular "identidad molecular global predice, no se reduce a receptores".

Mismo split por NEURONA honesto (by_j, postsináptica held-out, 20 semillas) que el desempate de E.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
SEEDS = 20
TEST_FRAC_NEURONS = 0.2
N_RANDOM_PANELS = 10

# Familias de receptores de neurotransmisor de C. elegans (ACh ionotr.+musc., GABA, Glu ionotr.+metab.)
_RECEPTOR_PREFIXES = ("acr-", "glr-", "glc-", "avr-", "nmr-", "gar-", "mgl-", "lgc-")
_RECEPTOR_EXACT = {"unc-29", "unc-38", "unc-63", "unc-49", "gab-1", "exp-1", "deg-3", "des-2",
                   "lev-1", "lev-8", "eat-2", "cup-4", "acr-2"}


def _is_receptor(gene: str) -> bool:
    g = gene.strip().lower()
    return g in _RECEPTOR_EXACT or any(g.startswith(p) for p in _RECEPTOR_PREFIXES)


def _expression(registry, threshold=2):
    cg = pd.read_csv(RAW / "cengen" / f"cengen_021821_threshold{threshold}.csv").set_index("gene_name")
    cols = [c for c in cg.columns if c != "Wormbase_ID"]
    cg = cg[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    genes = list(cg.index)
    reg = registry.sort_values("idx")
    X = np.zeros((len(reg), len(genes)))
    for k, cls in enumerate(reg["cengen_class"]):
        if cls in cg.columns:
            X[k] = cg[cls].to_numpy()
    keep = X.var(axis=0) > 0
    genes = [g for g, m in zip(genes, keep) if m]
    return X[:, keep], genes


def _bootstrap_ci(adv, n_boot=10000, seed=12345):
    adv = adv[np.isfinite(adv)]
    if adv.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(adv, size=adv.size, replace=True).mean() for _ in range(n_boot)])
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _auc_for_features(cols, ii, jj, y, pre_sign, Xexpr, tr, te):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([pre_sign[:, None], Xexpr[jj][:, cols]], axis=1)
    scaler = StandardScaler().fit(X[tr])
    clf = LogisticRegressionCV(Cs=5, cv=5, scoring="roc_auc", max_iter=2000, n_jobs=1,
                               l1_ratios=(0.0,), use_legacy_attributes=True)  # silencia FutureWarning sklearn>=1.9; no cambia cifras
    clf.fit(scaler.transform(X[tr]), y[tr])
    proba = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    return float(roc_auc_score(y[te], proba))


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
    n_rec = len(rec_cols)
    full_cols = np.arange(len(genes))
    print(f"N={n} genes={len(genes)} panel_receptores={n_rec} "
          f"(ejemplos: {[genes[i] for i in rec_cols[:12]]})", flush=True)

    sig_known = (cat.numpy() == 1) & np.isin(sign, [-1, 1])
    ii, jj = np.where(sig_known)
    y = (sign[sig_known] > 0).astype(int)
    pre_sign = sign_prior[ii]

    rng_panels = np.random.default_rng(777)
    random_panels = [rng_panels.choice(len(genes), size=n_rec, replace=False) for _ in range(N_RANDOM_PANELS)]

    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000 + seed)   # MISMA particion que el desempate by_j
        perm = rng.permutation(n)
        test_neurons = set(perm[:max(1, int(round(TEST_FRAC_NEURONS * n)))].tolist())
        in_test_j = np.array([j in test_neurons for j in jj])
        te = in_test_j
        tr = ~in_test_j
        if y[te].sum() < 1 or (1 - y[te]).sum() < 1 or y[tr].sum() < 1 or (1 - y[tr]).sum() < 1:
            continue
        auc_naive = roc_auc_score(y[te], pre_sign[te])
        auc_full = _auc_for_features(full_cols, ii, jj, y, pre_sign, Xexpr, tr, te)
        auc_rec = _auc_for_features(rec_cols, ii, jj, y, pre_sign, Xexpr, tr, te)
        auc_rand = [_auc_for_features(p, ii, jj, y, pre_sign, Xexpr, tr, te) for p in random_panels]
        rows.append({"seed": seed, "auc_naive": auc_naive, "auc_full": auc_full,
                     "auc_receptors": auc_rec, "auc_random_mean": float(np.mean(auc_rand)),
                     "delta_mech": float(auc_rec - np.mean(auc_rand))})
        print(f"  seed{seed}: full={auc_full:.3f} recept={auc_rec:.3f} rand={np.mean(auc_rand):.3f} "
              f"Δ_mec={auc_rec-np.mean(auc_rand):+.3f}", flush=True)

    rec = np.array([r["auc_receptors"] for r in rows])
    rnd = np.array([r["auc_random_mean"] for r in rows])
    full = np.array([r["auc_full"] for r in rows])
    dm = rec - rnd
    out = {
        "n_seeds_used": len(rows), "n_genes": len(genes), "n_receptor_panel": int(n_rec),
        "receptor_genes": [genes[i] for i in rec_cols],
        "auc_full_mean": float(full.mean()), "auc_receptors_mean": float(rec.mean()),
        "auc_random_mean": float(rnd.mean()),
        "delta_mech_mean": float(dm.mean()), "delta_mech_ci95": _bootstrap_ci(dm),
        "per_seed": rows,
    }
    if dm.size >= 2 and dm.std() > 0:
        out["delta_mech_ttest_p"] = float(stats.ttest_1samp(dm, 0.0).pvalue)
        try:
            out["delta_mech_wilcoxon_p"] = float(stats.wilcoxon(dm).pvalue)
        except Exception:
            out["delta_mech_wilcoxon_p"] = float("nan")
    (PROC / "triage_sign_receptors.json").write_text(json.dumps(out, indent=2, default=str))

    lo, hi = out["delta_mech_ci95"]
    p = out.get("delta_mech_ttest_p", float("nan"))
    go = "GO MECANISTICO (receptores > aleatorio)" if (p < 0.05 and lo > 0) else \
         "NO-GO mecanistico (receptores ~ aleatorio -> titular molecular-global)"
    print("\n===== RECEPTOR-PANEL de E =====")
    print(f"  panel receptores = {n_rec} genes")
    print(f"  AUC: full={out['auc_full_mean']:.3f}  receptores={out['auc_receptors_mean']:.3f}  "
          f"aleatorio(={n_rec} genes)={out['auc_random_mean']:.3f}")
    print(f"  Δ_mec (recept - aleatorio) = {out['delta_mech_mean']:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  "
          f"ttest_p={p:.4f}")
    print(f"  -> {go}")
    print(f"\nGuardado: {PROC/'triage_sign_receptors.json'}", flush=True)


if __name__ == "__main__":
    main()
