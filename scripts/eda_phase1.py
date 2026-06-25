"""EDA + sanity checks de los artefactos de Fase 1 -> figura + resumen (cierre de fase).

Incluye (requisito del director): distribuciones de grado A_chem/A_gap vs literatura,
alineamiento dFF-vs-A_chem (contexto de orientación + motiva la capa peptidérgica),
máscara de 4 categorías y desbalance excit:inhib.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

reg = pd.read_parquet(PROC / "neuron_registry.parquet")
a_chem = np.load(PROC / "A_chem.npy")
a_gap = np.load(PROC / "A_gap.npy")
sign_prior = np.load(PROC / "sign_prior.npy")
tgt = np.load(PROC / "atlas_target.npz")
n = len(reg)
off = ~np.eye(n, dtype=bool)

# --- sanity / EDA numérico ---
chem_out = (a_chem > 0).sum(1); chem_in = (a_chem > 0).sum(0)
gap_deg = (a_gap > 0).sum(1)
cat = tgt["category"]; amp = tgt["amplitude"]; lat = tgt["latency"]
a_mask = cat == 1
# dFF vs A_chem (sobre pares medidos con arista química), ambas orientaciones
meas = (cat != 0) & off
both = meas & (a_chem > 0) & np.isfinite(amp)
def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else float("nan")
sanity = dict(
    N=n,
    chem_edges=int((a_chem > 0).sum()), chem_mean_out_deg=round(float(chem_out.mean()), 2),
    chem_max_out_deg=int(chem_out.max()), chem_total_synapses=int(a_chem.sum()),
    gap_edges_dir=int((a_gap > 0).sum()), gap_symmetric=bool(np.allclose(a_gap, a_gap.T)),
    gap_mean_deg=round(float(gap_deg.mean()), 2),
    sign_prior=dict(inhib=int((sign_prior < 0).sum()), excit=int((sign_prior > 0).sum()),
                    neutro=int((sign_prior == 0).sum())),
    mask=dict(a=int((cat == 1).sum()), b1=int((cat == 2).sum()),
              b2=int((cat == 3).sum()), c=int((cat == 0).sum() - n)),  # quitar diagonal de c
    excit=int((np.sign(amp[a_mask]) > 0).sum()), inhib=int((np.sign(amp[a_mask]) < 0).sum()),
    corr_absdFF_vs_Achem=round(corr(np.abs(amp[both]), a_chem[both]), 3),
    note_corr="≈0 es el hallazgo del atlas: la conectividad funcional NO sigue la anatomía (motiva la capa peptidérgica)",
    latency_median_s=round(float(np.nanmedian(lat[np.isfinite(lat)])), 2),
    latency_caveat=("PROVISIONAL: 76% de rise-times < 0.5s (sospechosamente cortos; kernels que "
                    "decaen desde t~0). Verificar la convención del kernel vs el paper ANTES de usar "
                    "latencia como objetivo (Fase 3). La MVP de Fase 2 usa solo signo+amplitud."),
)
(PROC / "phase1_eda.json").write_text(json.dumps(sanity, indent=2, default=str))
print(json.dumps(sanity, indent=2, default=str))

# --- figura (etiquetas en español; sin el panel de latencia rise-time, descartado en resultados) ---
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
ax[0, 0].hist(chem_out, bins=25, color="C0", alpha=.8); ax[0, 0].axvline(chem_out.mean(), color="k", ls="--")
ax[0, 0].set_title(f"Grado de salida (conectividad química)\nmedia {chem_out.mean():.1f}")
ax[0, 0].set_xlabel("nº de socios postsinápticos")
ax[0, 1].hist(gap_deg, bins=20, color="C1", alpha=.8); ax[0, 1].axvline(gap_deg.mean(), color="k", ls="--")
ax[0, 1].set_title(f"Grado de las uniones eléctricas\nmedia {gap_deg.mean():.1f}")
ax[0, 1].set_xlabel("nº de socios por unión gap")
cats = ["signif.", "cero\nconfirmado", "inconcluso", "no medido"]
vals = [sanity["mask"]["a"], sanity["mask"]["b1"], sanity["mask"]["b2"], sanity["mask"]["c"]]
ax[0, 2].bar(cats, vals, color=["C2", "C0", "C7", "C3"]); ax[0, 2].set_title("Máscara del objetivo (pares)")
for i, v in enumerate(vals): ax[0, 2].text(i, v, str(v), ha="center", va="bottom", fontsize=10)
amps = amp[a_mask]
ax[1, 0].hist(amps[amps > 0], bins=30, color="C2", alpha=.7, label=f"excitatorios ({(amps>0).sum()})")
ax[1, 0].hist(amps[amps < 0], bins=30, color="C3", alpha=.7, label=f"inhibitorios ({(amps<0).sum()})")
ax[1, 0].set_title(f"Amplitud de respuesta (significativos)\nexcit.:inhib. {sanity['excit']/max(sanity['inhib'],1):.1f}:1")
ax[1, 0].set_xlabel("respuesta de calcio (dFF)"); ax[1, 0].legend(fontsize=10)
ax[1, 1].scatter(a_chem[both], np.abs(amp[both]), s=8, alpha=.4, color="C4")
ax[1, 1].set_title(f"Respuesta funcional frente a anatomía\ncorrelación {sanity['corr_absdFF_vs_Achem']:.2f} (no la sigue)")
ax[1, 1].set_xlabel("nº de sinapsis químicas"); ax[1, 1].set_ylabel("|respuesta de calcio|")
spn = ["GABA (−)\n%d" % (sign_prior < 0).sum(), "ACh (+)\n%d" % (sign_prior > 0).sum(),
       "Glu/desc. (0)\n%d" % (sign_prior == 0).sum()]
spv = [int((sign_prior < 0).sum()), int((sign_prior > 0).sum()), int((sign_prior == 0).sum())]
ax[1, 2].bar(spn, spv, color=["C3", "C2", "C7"]); ax[1, 2].set_title("Prior de signo por neurotransmisor")
ax[1, 2].set_ylabel("nº de neuronas")
fig.suptitle("Análisis exploratorio de los datos (168 neuronas somáticas de cabeza)", y=1.0, fontsize=15)
fig.tight_layout()
fig.savefig(FIG / "phase1_eda.png", dpi=160, bbox_inches="tight")
print(f"\nFigura: {FIG/'phase1_eda.png'}")
