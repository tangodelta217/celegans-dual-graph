"""Fase 2 — MVP anatómica: entrena el modelo + baselines sobre el atlas real y reporta métricas honestas.

Modelos: anatómico (A_chem/A_gap, use_peptidergic=False, W_chem init ∝ conteo×signo) vs RNN no
restringido (A_chem densa) vs baselines triviales (lineal sobre anatomía, media). Split por pares
held-out (fijo entre semillas). Métricas honestas: amplitud en significativos vs todos; signo en
significativos con inhibitorias desglosadas. ≥5 semillas. Resultados en MLflow.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import mlflow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.graph import ConnectomeGraph  # noqa: E402
from src.eval.metrics import atlas_prediction_metrics  # noqa: E402
from src.train import mvp  # noqa: E402

PROC = ROOT / "data" / "processed"
SEEDS = [int(s) for s in os.environ.get("MVP_SEEDS", "0,1,2,3,4").split(",")]
N_STEPS = int(os.environ.get("MVP_NSTEPS", "1500"))
SPLIT_SEED = 7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_data():
    reg = __import__("pandas").read_parquet(PROC / "neuron_registry.parquet")
    a_chem = torch.from_numpy(np.load(PROC / "A_chem.npy")).float()
    a_gap = torch.from_numpy(np.load(PROC / "A_gap.npy")).float()
    a_pep = torch.from_numpy(np.load(PROC / "A_pep_mask_mid.npy"))
    sign_prior = torch.from_numpy(np.load(PROC / "sign_prior.npy")).long()
    tgt = np.load(PROC / "atlas_target.npz")
    amp = torch.from_numpy(tgt["amplitude"]).float()
    cat = torch.from_numpy(tgt["category"]).long()
    graph = ConnectomeGraph(a_chem=(a_chem > 0), a_gap=(a_gap > 0), a_pep=a_pep.bool(),
                            sign_prior=sign_prior)
    return reg, graph, a_chem, a_gap, a_pep, sign_prior, amp, cat


def agg(metric_list, key):
    vals = [m[key] for m in metric_list if key in m and m[key] == m[key]]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), 0.0)


def main():
    from scipy import stats
    reg, graph, a_chem, a_gap, a_pep, sign_prior, amp, cat = load_data()
    n = graph.n
    # Saneado: pares medidos con dFF no finito no son objetivo usable -> tratarlos como 'c'.
    nan_amp = ~torch.isfinite(amp)
    n_nan = int((nan_amp & (cat > 0)).sum())
    cat[nan_amp] = 0
    amp = torch.nan_to_num(amp, nan=0.0)
    print(f"saneado: {n_nan} pares medidos con dFF no finito -> excluidos (c)")
    stim = mvp.StimSpec()
    w_init = mvp.init_w_chem_from_prior(a_chem, sign_prior)
    feats = [a_chem, a_gap, a_pep.float()]

    db = PROC.parent / "results" / "mlflow.db"
    (PROC.parent / "results").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    mlflow.set_experiment("mvp_anatomical")

    # nº de parámetros (contexto para la comparación anatómico vs RNN denso)
    n_par_anat = int((graph.a_chem.sum()) + (graph.a_gap.sum()))
    n_par_rnn = int(n * (n - 1) + graph.a_gap.sum())
    print(f"device={DEVICE}  N={n}  params anat={n_par_anat}  params rnn_denso={n_par_rnn}")

    results = {"anatomico": [], "rnn_denso": [], "lineal_anatomia": [], "media": []}
    for seed in SEEDS:
        # SPLIT POR SEMILLA: anatómico, RNN y baselines comparten el MISMO split (pareado)
        split = mvp.pair_split(cat, test_frac=0.2, seed=seed)
        train_m, test_m = split["train"], split["test"]
        _, r_anat, _ = mvp.train_response_model(graph, amp, cat, train_m, stim, w_chem_init=w_init,
                                                n_steps=N_STEPS, lr=1e-2, seed=seed, device=DEVICE)
        gdense = mvp.dense_graph(n, graph.a_gap, graph.a_pep, graph.sign_prior)
        _, r_rnn, _ = mvp.train_response_model(gdense, amp, cat, train_m, stim, w_chem_init=None,
                                               n_steps=N_STEPS, lr=1e-2, weight_decay=1e-3,
                                               seed=seed, device=DEVICE)
        r_lin = mvp.baseline_linear(amp, train_m, test_m, feats)
        r_mean = mvp.baseline_mean(amp, train_m)
        results["anatomico"].append(atlas_prediction_metrics(r_anat.cpu(), amp, cat, test_m))
        results["rnn_denso"].append(atlas_prediction_metrics(r_rnn.cpu(), amp, cat, test_m))
        results["lineal_anatomia"].append(atlas_prediction_metrics(r_lin, amp, cat, test_m))
        results["media"].append(atlas_prediction_metrics(r_mean, amp, cat, test_m))
        print(f"seed {seed}: anat auc={results['anatomico'][-1].get('sign_auc', float('nan')):.3f} "
              f"inh_rec={results['anatomico'][-1].get('inhib_recall', float('nan')):.3f} | "
              f"rnn auc={results['rnn_denso'][-1].get('sign_auc', float('nan')):.3f}")

    keys = ["amp_corr_significant", "amp_corr_all_measured", "sign_acc_significant",
            "sign_auc", "inhib_recall", "inhib_precision"]
    table = {name: {k: agg(lst, k) for k in keys} for name, lst in results.items()}

    # TEST PAREADO anatómico vs RNN denso (mismos splits) sobre AUC de signo e inhib_recall
    def paired(metric):
        a = np.array([m.get(metric, np.nan) for m in results["anatomico"]])
        b = np.array([m.get(metric, np.nan) for m in results["rnn_denso"]])
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        diff = a - b
        out = {"n": int(ok.sum()), "mean_diff": float(diff.mean()),
               "anat_mean": float(a.mean()), "rnn_mean": float(b.mean())}
        if ok.sum() >= 2 and diff.std() > 0:
            out["ttest_rel_p"] = float(stats.ttest_rel(a, b).pvalue)
            try:
                out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
            except Exception:
                out["wilcoxon_p"] = float("nan")
        return out
    paired_tests = {"sign_auc": paired("sign_auc"), "inhib_recall": paired("inhib_recall")}

    # TEST DE VARIANZA (Levene): ¿el prior reduce la varianza entre semillas? (anat vs RNN)
    def variance_test(metric):
        a = np.array([m.get(metric, np.nan) for m in results["anatomico"]])
        b = np.array([m.get(metric, np.nan) for m in results["rnn_denso"]])
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        out = {"anat_std": float(a.std(ddof=1)), "rnn_std": float(b.std(ddof=1)),
               "var_ratio_rnn_over_anat": float((b.var(ddof=1) + 1e-12) / (a.var(ddof=1) + 1e-12))}
        if len(a) >= 2 and len(b) >= 2:
            try:
                out["levene_p"] = float(stats.levene(a, b).pvalue)
            except Exception:
                out["levene_p"] = float("nan")
        return out
    variance_tests = {"sign_auc": variance_test("sign_auc"), "inhib_recall": variance_test("inhib_recall")}
    per_seed = {name: {k: [m.get(k, None) for m in lst] for k in ["sign_auc", "inhib_recall", "amp_corr_significant"]}
                for name, lst in results.items()}

    with mlflow.start_run(run_name="mvp_summary"):
        mlflow.log_params({"n_steps": N_STEPS, "seeds": str(SEEDS), "split": "per_seed",
                           "device": DEVICE, "params_anat": n_par_anat, "params_rnn": n_par_rnn})
        for name, d in table.items():
            for k, (mu, sd) in d.items():
                if mu == mu:
                    mlflow.log_metric(f"{name}/{k}", mu)
        for met, pt in paired_tests.items():
            if "ttest_rel_p" in pt:
                mlflow.log_metric(f"paired/{met}/ttest_p", pt["ttest_rel_p"])
                mlflow.log_metric(f"paired/{met}/mean_diff", pt["mean_diff"])

    print("\n===== MVP — métricas honestas (test held-out, media±std, split por semilla) =====")
    print(f"{'modelo':18s} {'amp_sig':>13s} {'amp_all':>13s} {'sign_auc':>13s} {'inh_rec':>12s} {'inh_prec':>12s}")
    for name, d in table.items():
        def c(k): return f"{d[k][0]:.3f}±{d[k][1]:.2f}" if d[k][0] == d[k][0] else "   nan"
        print(f"{name:18s} {c('amp_corr_significant'):>13s} {c('amp_corr_all_measured'):>13s} "
              f"{c('sign_auc'):>13s} {c('inhib_recall'):>12s} {c('inhib_precision'):>12s}")
    print("\n--- TEST PAREADO anatómico vs RNN denso (mismos splits) ---")
    for met, pt in paired_tests.items():
        print(f"{met}: anat={pt['anat_mean']:.3f} rnn={pt['rnn_mean']:.3f} diff={pt['mean_diff']:+.3f} "
              f"ttest_p={pt.get('ttest_rel_p', float('nan')):.4f} wilcoxon_p={pt.get('wilcoxon_p', float('nan')):.4f} (n={pt['n']})")
    print("--- TEST DE VARIANZA (Levene) anat vs RNN ---")
    for met, vt in variance_tests.items():
        print(f"{met}: anat_std={vt['anat_std']:.3f} rnn_std={vt['rnn_std']:.3f} "
              f"var_ratio={vt['var_ratio_rnn_over_anat']:.2f} levene_p={vt.get('levene_p', float('nan')):.4f}")
    out = {"table": {n_: {k: list(v) for k, v in d.items()} for n_, d in table.items()},
           "paired_tests": paired_tests, "variance_tests": variance_tests, "per_seed": per_seed,
           "params": {"anat": n_par_anat, "rnn_denso": n_par_rnn}}
    (PROC / "mvp_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nGuardado: {PROC/'mvp_metrics.json'}  | MLflow exp 'mvp_anatomical'")


if __name__ == "__main__":
    main()
