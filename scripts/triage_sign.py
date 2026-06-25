"""Triage E — Predicción de signo desde expresión génica.

¿Las features de expresión (receptores POSTsinápticos, CeNGEN) predicen el signo de la propagación
mejor que la regla ingenua del neurotransmisor PREsináptico? El signo del glutamato es postsináptico
(canal de cloruro vs catiónico) ⇒ la expresión de j es la feature biológicamente correcta.

Diseño (pre-registro `thesis/preregistro_triage.md`, congelado):
  - objetivo: signo del atlas en pares significativos (category==1), excit(+)=1 / inhib(-)=0.
  - baseline: score = sign_prior[i] (NT presináptico). AUC vs signo verdadero.
  - upgrade: logística L2 (C por CV) con features = sign_prior[i] + expresion postsinaptica de j.
  - held-out por pares (test_frac=0.2, semillas 0-9). ΔAUC pareado + CI95 bootstrap.
  - GO: regla ingenua AUC>=0.60 Y expresion anade ΔAUC>=0.03 (CI excluye 0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.mvp import pair_split  # noqa: E402
import torch  # noqa: E402

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
SEEDS = 10


def _expression_matrix(registry: pd.DataFrame, threshold: int = 2) -> tuple[np.ndarray, list]:
    """[N, n_genes] de expresion por neurona (via cengen_class). Genes con varianza 0 se descartan."""
    cg = pd.read_csv(RAW / "cengen" / f"cengen_021821_threshold{threshold}.csv").set_index("gene_name")
    cols = [c for c in cg.columns if c != "Wormbase_ID"]
    cg = cg[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    genes = list(cg.index)
    reg = registry.sort_values("idx")
    n = len(reg)
    X = np.zeros((n, len(genes)), dtype=float)
    for k, cls in enumerate(reg["cengen_class"]):
        if cls in cg.columns:
            X[k] = cg[cls].to_numpy()
    var = X.var(axis=0)
    keep = var > 0
    return X[:, keep], [g for g, m in zip(genes, keep) if m]


def _bootstrap_ci(adv, n_boot=10000, seed=12345):
    adv = adv[np.isfinite(adv)]
    if adv.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(adv, size=adv.size, replace=True).mean() for _ in range(n_boot)])
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main():
    from scipy import stats
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    registry = pd.read_parquet(PROC / "neuron_registry.parquet")
    sign_prior = np.load(PROC / "sign_prior.npy").astype(float)
    tgt = np.load(PROC / "atlas_target.npz")
    sign = tgt["sign"]                      # +1/-1/0 en significativos
    cat = torch.from_numpy(tgt["category"]).long()
    n = cat.shape[0]

    Xexpr, genes = _expression_matrix(registry)
    print(f"N={n} genes_utiles={len(genes)} significativos={int((cat==1).sum())}", flush=True)

    # pares significativos con signo conocido (+/-)
    sig_known = (cat.numpy() == 1) & np.isin(sign, [-1, 1])
    ii, jj = np.where(sig_known)
    y = (sign[sig_known] > 0).astype(int)        # excit=1, inhib=0
    pre_sign = sign_prior[ii]                     # feature baseline (NT presinaptico)
    post_expr = Xexpr[jj]                         # expresion postsinaptica de j
    X_up = np.concatenate([pre_sign[:, None], post_expr], axis=1)
    print(f"pares con signo: {len(y)} (excit={int(y.sum())}, inhib={int((1-y).sum())})", flush=True)

    # mapa (i,j)->indice en el vector de pares, para cruzar con el split por pares
    pair_pos = {(int(a), int(b)): t for t, (a, b) in enumerate(zip(ii, jj))}

    rows = []
    for seed in range(SEEDS):
        sp = pair_split(cat, test_frac=0.2, seed=seed)
        tr_mask = sp["train"].numpy(); te_mask = sp["test"].numpy()
        tr_idx = [pair_pos[(int(a), int(b))] for a, b in zip(*np.where(tr_mask & sig_known))]
        te_idx = [pair_pos[(int(a), int(b))] for a, b in zip(*np.where(te_mask & sig_known))]
        ytr, yte = y[tr_idx], y[te_idx]
        if yte.sum() < 1 or (1 - yte).sum() < 1 or ytr.sum() < 1 or (1 - ytr).sum() < 1:
            print(f"  seed{seed}: split sin ambas clases -> excluido", flush=True)
            continue
        # baseline: score = signo NT presinaptico
        auc_base = roc_auc_score(yte, pre_sign[te_idx])
        # upgrade: logistica L2 sobre [pre_sign, expr postsinaptica]
        scaler = StandardScaler().fit(X_up[tr_idx])
        clf = LogisticRegressionCV(Cs=5, cv=5, scoring="roc_auc", max_iter=2000, n_jobs=1,
                                   l1_ratios=(0.0,), use_legacy_attributes=True)  # silencia FutureWarning sklearn>=1.9; no cambia cifras
        clf.fit(scaler.transform(X_up[tr_idx]), ytr)
        proba = clf.predict_proba(scaler.transform(X_up[te_idx]))[:, 1]
        auc_up = roc_auc_score(yte, proba)
        rows.append({"seed": seed, "n_test": int(len(yte)), "auc_naive": float(auc_base),
                     "auc_upgrade": float(auc_up), "delta": float(auc_up - auc_base)})
        print(f"  seed{seed}: naive={auc_base:.3f} upgrade={auc_up:.3f} delta={auc_up-auc_base:+.3f} "
              f"(n_test={len(yte)})", flush=True)

    naive = np.array([r["auc_naive"] for r in rows])
    up = np.array([r["auc_upgrade"] for r in rows])
    adv = up - naive
    out = {
        "n_seeds_used": len(rows), "n_genes": len(genes),
        "auc_naive_mean": float(naive.mean()) if naive.size else float("nan"),
        "auc_naive_std": float(naive.std(ddof=1)) if naive.size > 1 else 0.0,
        "auc_upgrade_mean": float(up.mean()) if up.size else float("nan"),
        "auc_upgrade_std": float(up.std(ddof=1)) if up.size > 1 else 0.0,
        "delta_mean": float(adv.mean()) if adv.size else float("nan"),
        "bootstrap_ci95": _bootstrap_ci(adv),
        "per_seed": rows,
    }
    if adv.size >= 2 and adv.std() > 0:
        out["ttest_p"] = float(stats.ttest_1samp(adv, 0.0).pvalue)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(adv).pvalue)
        except Exception:
            out["wilcoxon_p"] = float("nan")
    (PROC / "triage_sign.json").write_text(json.dumps(out, indent=2, default=str))

    lo, hi = out["bootstrap_ci95"]
    naive_m = out["auc_naive_mean"]
    go = "GO" if (naive_m >= 0.60 and out["delta_mean"] >= 0.03 and lo > 0) else (
        "no-go suave" if naive_m >= 0.75 else "no-go")
    print("\n===== TRIAGE E: signo desde expresion =====")
    print(f"  regla ingenua (NT presinaptico): AUC = {naive_m:.3f} +/- {out['auc_naive_std']:.3f}")
    print(f"  +expresion postsinaptica:        AUC = {out['auc_upgrade_mean']:.3f} +/- {out['auc_upgrade_std']:.3f}")
    print(f"  ΔAUC = {out['delta_mean']:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  ttest_p={out.get('ttest_p', float('nan')):.4f}")
    print(f"  -> {go}  (GO si naive>=0.60 Y Δ>=0.03 Y CI>0)")
    print(f"\nGuardado: {PROC/'triage_sign.json'}", flush=True)


if __name__ == "__main__":
    main()
