"""Diagnóstico model-free (read temprano de la premisa de H1, Fase 3).

Entre pares SIGNIFICATIVOS del atlas: ¿la pertenencia a A_pep (mid-range) añade poder
explicativo sobre la propiedad funcional (escala temporal lenta; amplitud) MÁS ALLÁ de la
fuerza anatómica A_chem? Si A_pep no añade nada -> el modelo difícilmente la encontrará
(aviso temprano de H0). Si añade -> hay señal que capturar. Model-free, sin entrenar nada.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
a_chem = np.load(PROC / "A_chem.npy")
a_pep = np.load(PROC / "A_pep_mask_mid.npy").astype(float)
tgt = np.load(PROC / "atlas_target.npz")
cat, amp, lat = tgt["category"], tgt["amplitude"], tgt["latency"]
n = cat.shape[0]
off = ~np.eye(n, dtype=bool)
sig = (cat == 1) & off

print(f"pares significativos: {int(sig.sum())}  | de ellos en A_pep: {int((sig & (a_pep>0)).sum())} "
      f"({(a_pep[sig]>0).mean():.1%})")


def added_power(y_name, ymask):
    m = sig & ymask
    y = (lat if y_name == "escala_temporal" else np.abs(amp))[m]
    ac = a_chem[m]; ap = a_pep[m]
    X_red = np.stack([ac, np.ones_like(ac)], 1)               # A_chem + intercepto
    X_full = np.stack([ac, ap, np.ones_like(ac)], 1)          # + pertenencia A_pep
    def r2(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        ss = ((y - y.mean()) ** 2).sum()
        return 1 - (resid ** 2).sum() / ss, beta
    r2r, _ = r2(X_red); r2f, betaf = r2(X_full)
    nobs = len(y); dR2 = r2f - r2r
    F = (dR2 / 1) / ((1 - r2f) / (nobs - 3)) if r2f < 1 else np.inf
    p = float(stats.f.sf(F, 1, nobs - 3))
    # comparación de grupos: A_pep-miembro vs no, en la propiedad funcional
    g1 = y[ap > 0]; g0 = y[ap == 0]
    mw = stats.mannwhitneyu(g1, g0, alternative="two-sided") if len(g1) and len(g0) else None
    return dict(n=nobs, R2_Achem=round(r2r, 4), R2_Achem_Apep=round(r2f, 4), deltaR2=round(dR2, 4),
                F=round(float(F), 3), p_Apep=p, beta_Apep=round(float(betaf[1]), 4),
                median_Apep=round(float(np.median(g1)), 3) if len(g1) else None,
                median_noApep=round(float(np.median(g0)), 3) if len(g0) else None,
                mannwhitney_p=round(float(mw.pvalue), 4) if mw else None)


out = {"escala_temporal": added_power("escala_temporal", np.isfinite(lat)),
       "amplitud_abs": added_power("amplitud_abs", np.isfinite(amp))}
print(json.dumps(out, indent=2))
(PROC / "h1_premise_diag.json").write_text(json.dumps(out, indent=2))
