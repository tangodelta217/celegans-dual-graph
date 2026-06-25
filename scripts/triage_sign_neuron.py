"""Triage E — DESEMPATE por split por NEURONA (señal real vs leakage por-neurona).

El triage E original (split por PAR) dio ΔAUC=+0.124 (expresión postsináptica bate la regla
ingenua del NT presináptico). Caveat: la misma neurona j aparece como postsináptica en train y test
⇒ la AUC puede inflarse por memorización del signo típico de j vía su expresión. Este desempate
parte los datos por NEURONA: el modelo nunca ve la expresión de las neuronas de test.

Criterio CONGELADO (antes de ver el resultado, fijado por el director):
  - GO  = ΔAUC SOBREVIVE significativo bajo split por neurona (cualquier magnitud; un Δ menor pero
          significativo SIN leakage es MÁS fuerte que el +0.124 con leakage — "purificado").
  - NO-GO = ΔAUC colapsa a no significativo ⇒ era memorización por-neurona.
  - NO se inventa umbral de magnitud nuevo: solo significancia bajo el split honesto.

Dos variantes:
  - by_j (PRIMARIA del GO): test = pares cuya neurona POSTsináptica j está held-out (la expresión es
    de j ⇒ ataca el leakage directo; conserva potencia).
  - disjoint (robustez estricta): i Y j ambos held-out (cero solape de neuronas; menos potencia).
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

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
SEEDS = 20          # mas semillas que el split por par: el split por neurona tiene mas varianza
TEST_FRAC_NEURONS = 0.2


def _expression_matrix(registry: pd.DataFrame, threshold: int = 2):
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
    return X[:, keep], int(keep.sum())


def _bootstrap_ci(adv, n_boot=10000, seed=12345):
    adv = adv[np.isfinite(adv)]
    if adv.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(adv, size=adv.size, replace=True).mean() for _ in range(n_boot)])
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def run_variant(mode, ii, jj, y, pre_sign, X_up, n, seeds):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        perm = rng.permutation(n)
        n_test = max(1, int(round(TEST_FRAC_NEURONS * n)))
        test_neurons = set(perm[:n_test].tolist())
        in_test_i = np.array([i in test_neurons for i in ii])
        in_test_j = np.array([j in test_neurons for j in jj])
        if mode == "by_j":
            te = in_test_j
            tr = ~in_test_j
        else:  # disjoint: ambos extremos en su lado
            te = in_test_i & in_test_j
            tr = (~in_test_i) & (~in_test_j)
        ytr, yte = y[tr], y[te]
        if yte.sum() < 1 or (1 - yte).sum() < 1 or ytr.sum() < 1 or (1 - ytr).sum() < 1:
            continue
        auc_base = roc_auc_score(yte, pre_sign[te])
        scaler = StandardScaler().fit(X_up[tr])
        clf = LogisticRegressionCV(Cs=5, cv=5, scoring="roc_auc", max_iter=2000, n_jobs=1,
                                   l1_ratios=(0.0,), use_legacy_attributes=True)  # silencia FutureWarning sklearn>=1.9; no cambia cifras
        clf.fit(scaler.transform(X_up[tr]), ytr)
        proba = clf.predict_proba(scaler.transform(X_up[te]))[:, 1]
        auc_up = roc_auc_score(yte, proba)
        rows.append({"seed": seed, "n_test": int(te.sum()), "auc_naive": float(auc_base),
                     "auc_upgrade": float(auc_up), "delta": float(auc_up - auc_base)})
    return rows


def summarize(rows):
    from scipy import stats
    naive = np.array([r["auc_naive"] for r in rows])
    up = np.array([r["auc_upgrade"] for r in rows])
    adv = up - naive
    out = {
        "n_seeds_used": len(rows),
        "auc_naive_mean": float(naive.mean()) if naive.size else float("nan"),
        "auc_upgrade_mean": float(up.mean()) if up.size else float("nan"),
        "delta_mean": float(adv.mean()) if adv.size else float("nan"),
        "delta_std": float(adv.std(ddof=1)) if adv.size > 1 else 0.0,
        "bootstrap_ci95": _bootstrap_ci(adv),
        "median_n_test": float(np.median([r["n_test"] for r in rows])) if rows else float("nan"),
        "per_seed": rows,
    }
    if adv.size >= 2 and adv.std() > 0:
        out["ttest_p"] = float(stats.ttest_1samp(adv, 0.0).pvalue)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(adv).pvalue)
        except Exception:
            out["wilcoxon_p"] = float("nan")
    return out


def main():
    registry = pd.read_parquet(PROC / "neuron_registry.parquet")
    sign_prior = np.load(PROC / "sign_prior.npy").astype(float)
    tgt = np.load(PROC / "atlas_target.npz")
    sign = tgt["sign"]
    cat = torch.from_numpy(tgt["category"]).long()
    n = cat.shape[0]
    Xexpr, n_genes = _expression_matrix(registry)

    sig_known = (cat.numpy() == 1) & np.isin(sign, [-1, 1])
    ii, jj = np.where(sig_known)
    y = (sign[sig_known] > 0).astype(int)
    pre_sign = sign_prior[ii]
    X_up = np.concatenate([pre_sign[:, None], Xexpr[jj]], axis=1)
    print(f"N={n} genes={n_genes} pares_signo={len(y)} (excit={int(y.sum())}, inhib={int((1-y).sum())})",
          flush=True)

    results = {}
    for mode in ("by_j", "disjoint"):
        print(f"\n===== split por neurona: {mode} =====", flush=True)
        rows = run_variant(mode, ii, jj, y, pre_sign, X_up, n, SEEDS)
        s = summarize(rows)
        results[mode] = s
        lo, hi = s["bootstrap_ci95"]
        sig = "SIGNIFICATIVO" if (s.get("ttest_p", 1.0) < 0.05 and lo > 0) else "n.s."
        print(f"  semillas usadas={s['n_seeds_used']} (n_test mediana={s['median_n_test']:.0f})")
        print(f"  naive AUC={s['auc_naive_mean']:.3f}  upgrade AUC={s['auc_upgrade_mean']:.3f}")
        print(f"  ΔAUC={s['delta_mean']:+.4f} +/- {s['delta_std']:.3f}  CI95=[{lo:+.4f},{hi:+.4f}]  "
              f"ttest_p={s.get('ttest_p', float('nan')):.4f}  wilcoxon_p={s.get('wilcoxon_p', float('nan')):.4f}")
        print(f"  -> {sig}", flush=True)

    results["reference_by_pair_delta"] = 0.124   # del triage E original (split por par)
    (PROC / "triage_sign_neuron.json").write_text(json.dumps(results, indent=2, default=str))

    print("\n===== DESEMPATE E: cuanto del +0.124 (por par) era leakage =====")
    for mode in ("by_j", "disjoint"):
        s = results[mode]
        lo, hi = s["bootstrap_ci95"]
        go = "GO (sobrevive)" if (s.get("ttest_p", 1.0) < 0.05 and lo > 0) else "NO-GO (colapsa = leakage)"
        leak = 0.124 - s["delta_mean"]
        print(f"  {mode:9s}: Δ={s['delta_mean']:+.4f} (CI[{lo:+.4f},{hi:+.4f}], p={s.get('ttest_p', float('nan')):.4f})  "
              f"vs +0.124 por par  =>  leakage~{leak:+.4f}  ->  {go}")
    print(f"\nGuardado: {PROC/'triage_sign_neuron.json'}", flush=True)


if __name__ == "__main__":
    main()
