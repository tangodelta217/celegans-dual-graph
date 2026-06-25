"""Objetivo supervisado del atlas (procesado) + máscara de 4 categorías, por el registro.

Decisión #4: objetivo = (signo, amplitud, latencia) por par, sin NWB, vía `wormneuroatlas`.
Máscara de 4 categorías (usa q y el test de equivalencia q_eq):
  (a)  q < 0.05                 -> objetivo NO-NULO (alta confianza)            cat=1, peso alto
  (b1) no (a) y q_eq < 0.05     -> CERO CONFIRMADO (negativo fuerte)            cat=2, peso alto
  (b2) medido, ni (a) ni (b1)   -> INCONCLUSO (poca potencia)                   cat=3, peso bajo
  (c)  occ == 0                 -> NO medido                                    cat=0, peso 0 (excluido)
"no medido != cero" aplica SOLO a (c). La latencia (rise-time) se extrae de los parámetros
crudos del kernel del h5 (NO del get_kernel buggeado).
"""

from __future__ import annotations

import numpy as np
import wormneuroatlas as wa

Q_SIG = 0.05
Q_EQ = 0.05
W_A, W_B1, W_B2, W_C = 1.0, 1.0, 0.2, 0.0
_TGRID = np.arange(0.0, 40.0, 0.05)   # grid fino que cubre el tail (atlas: ventana ~30 s)


def _temporal_scale(kernel_raw: np.ndarray) -> float:
    """Escala temporal ROBUSTA del kernel = centro de masa (escala integral) de |kernel(t)|.

    ``tau = ∫ t·|k(t)| dt / ∫ |k(t)| dt``. NO se usa el rise-time-al-pico (= 0 si el kernel
    pica en t≈0, lo que NO es latencia). La escala integral captura la **persistencia lenta**
    de la respuesta (firma temporal de la capa peptidérgica). Mediana ≈ 5 s sobre los pares
    significativos (consistente con Randi 2023: respuestas de segundos), sin artefacto de ~0.
    """
    if kernel_raw is None or len(kernel_raw) == 0:
        return np.nan
    exp = [{"g": k[0], "factor": k[1], "power_t": k[2], "branch": k[3]}
           for k in np.asarray(kernel_raw).reshape(-1, 4)]
    y = np.abs(wa.ExponentialConvolution_min(exp).eval(_TGRID))
    s = y.sum()
    return float((_TGRID * y).sum() / s) if s > 0 else np.nan


def build_atlas_target(atlas, registry, strain: str = "wt") -> dict:
    """Devuelve el objetivo del atlas + máscara de 4 categorías + pesos, indexado por el registro."""
    ai = registry["ai"].to_numpy()
    sub = np.ix_(ai, ai)
    # ORIENTACIÓN: el atlas indexa [respondedora, estimulada] (su connectome documenta
    # "chem[i,j] = de j a i"; get_kernel = par "i<-j"). Transponemos a la convención del
    # proyecto W[fuente=estimulada, destino=respondedora], coherente con A_chem.
    dFF = atlas.get_signal_propagation_map(strain)[sub].T
    q = atlas.get_signal_propagation_q(strain)[sub].T
    q_eq = atlas.get_signal_propagation_q_eq(strain)[sub].T
    occ = atlas.get_signal_propagation_occurrence_matrix(strain)[sub].T
    n = len(registry)
    offdiag = ~np.eye(n, dtype=bool)

    measured = (occ > 0) & offdiag
    a = measured & (q < Q_SIG)
    b1 = measured & ~a & (q_eq < Q_EQ)
    b2 = measured & ~a & ~b1
    c = (~measured) & offdiag

    category = np.zeros((n, n), dtype=int)   # 0=c por defecto (incl. diagonal)
    category[a], category[b1], category[b2] = 1, 2, 3
    weight = np.zeros((n, n), dtype=float)
    weight[a], weight[b1], weight[b2] = W_A, W_B1, W_B2

    sign = np.zeros((n, n), dtype=int)
    sign[a] = np.sign(np.nan_to_num(dFF[a])).astype(int)   # dFF puede tener NaN en algún par
    amplitude = np.where(measured, dFF, 0.0)

    # escala temporal (robusta) solo para (a) (respuestas significativas)
    latency = np.full((n, n), np.nan)
    kernels = atlas.funatlas_h5[strain]["kernels"]
    for i, j in np.argwhere(a):
        # par W (i=estímulo, j=respuesta) -> kernel del atlas en [resp=j, estim=i]
        latency[i, j] = _temporal_scale(kernels[ai[j], ai[i]][:])

    return dict(
        dFF=dFF, q=q, q_eq=q_eq, occ=occ,
        category=category, weight=weight, sign=sign, amplitude=amplitude, latency=latency,
        counts=dict(a=int(a.sum()), b1=int(b1.sum()), b2=int(b2.sum()), c=int(c.sum()),
                    a_excit=int((sign[a] > 0).sum()), a_inhib=int((sign[a] < 0).sum()),
                    latency_ok=int(np.isfinite(latency).sum())),
    )
