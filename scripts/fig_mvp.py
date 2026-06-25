"""Figura del resultado de la MVP (Fase 2): métricas honestas por modelo (media±std)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
_raw = json.loads((ROOT / "data" / "processed" / "mvp_metrics.json").read_text())
data = _raw.get("table", _raw)   # nuevo formato {table, paired_tests, params} o plano

models = ["anatomico", "rnn_denso", "lineal_anatomia", "media"]
labels = ["Anatómico\n(restringido)", "RNN denso\n(no restr.)", "Lineal\n(anatomía)", "Media\n(trivial)"]
metrics = [("sign_auc", "AUC de signo", 0.5), ("inhib_recall", "Recall inhibitorias", 0.0),
           ("amp_corr_significant", "Corr amplitud (signif.)", 0.0)]
colors = ["C2", "C0", "C7", "C3"]

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (key, title, ref) in zip(axs, metrics):
    mus = [data[m].get(key, [np.nan, 0])[0] for m in models]
    sds = [data[m].get(key, [np.nan, 0])[1] for m in models]
    ax.bar(range(len(models)), mus, yerr=sds, color=colors, capsize=4)
    if ref is not None:
        ax.axhline(ref, ls="--", lw=0.9, color="k", alpha=.6, label=f"ref={ref}")
        ax.legend(fontsize=8)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title); ax.grid(axis="y", alpha=.3)
    for i, v in enumerate(mus):
        if v == v:
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
fig.suptitle("MVP anatómica — métricas honestas en pares held-out (5 semillas)", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "mvp_metrics.png", dpi=130, bbox_inches="tight")
print(f"Figura: {FIG/'mvp_metrics.png'}")
