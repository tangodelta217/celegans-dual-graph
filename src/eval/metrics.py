"""Métricas de evaluación.

En Fase 0 la métrica central es la **correlación de recuperación de pesos**: cuánto se
parecen los pesos recuperados a los verdaderos sobre el soporte de la máscara. Las
métricas del atlas (AUC de signo, correlación de fuerza, error de latencia) llegan en
Fases 2-3.
"""

from __future__ import annotations

import torch
from torch import Tensor


def pearson_corr(a: Tensor, b: Tensor) -> float:
    """Correlación de Pearson entre dos vectores aplanados.

    Devuelve ``nan`` si alguno tiene varianza nula (no informativo).
    """
    # detach: la métrica debe ser segura aunque el llamante pase pesos del modelo
    # (requires_grad=True) fuera de un bloque no_grad (p. ej. logging en Fases 2-3).
    a = a.detach().reshape(-1).to(torch.float64)
    b = b.detach().reshape(-1).to(torch.float64)
    if a.numel() != b.numel():
        raise ValueError(f"longitudes distintas: {a.numel()} vs {b.numel()}")
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if denom == 0:
        return float("nan")
    return float((a @ b) / denom)


def atlas_prediction_metrics(r_pred: Tensor, target_amp: Tensor, category: Tensor,
                             test_mask: Tensor) -> dict:
    """Métricas HONESTAS de predicción del atlas sobre pares held-out (test).

    Reporta amplitud por separado en SIGNIFICATIVOS (a) y en TODOS los medidos (esta última se
    infla por los ~95% de ceros), y el signo en significativos con inhibitorias DESGLOSADAS
    (un modelo que prediga cero no debe "ganar"). category: 1=a, 2=b1, 3=b2, 0=c.
    """
    import numpy as np
    rp = r_pred.detach().cpu().double().numpy()
    ta = target_amp.detach().cpu().double().numpy()
    cat = category.detach().cpu().numpy()
    tm = test_mask.detach().cpu().numpy().astype(bool)

    finite = np.isfinite(ta) & np.isfinite(rp)   # descartar pares con dFF/predicción no finita
    sig = tm & (cat == 1) & finite
    meas = tm & (cat > 0) & finite

    def _corr(a, b):
        if a.size < 2 or a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    out = {
        "n_test_significant": int(sig.sum()),
        "n_test_measured": int(meas.sum()),
        "amp_corr_significant": _corr(rp[sig], ta[sig]),
        "amp_corr_all_measured": _corr(rp[meas], ta[meas]),   # inflada por ceros (reportar aparte)
    }
    if sig.sum() >= 2:
        true_sign = np.sign(ta[sig]); pred_sign = np.sign(rp[sig])
        out["sign_acc_significant"] = float((true_sign == pred_sign).mean())
        inhib_true = true_sign < 0
        inhib_pred = pred_sign < 0
        tp = int((inhib_true & inhib_pred).sum())
        out["n_test_inhib"] = int(inhib_true.sum())
        out["inhib_recall"] = (tp / max(int(inhib_true.sum()), 1))
        out["inhib_precision"] = (tp / max(int(inhib_pred.sum()), 1))
        # AUC del signo (excit=1) si hay ambas clases
        if inhib_true.any() and (~inhib_true).any():
            try:
                from sklearn.metrics import roc_auc_score
                out["sign_auc"] = float(roc_auc_score((~inhib_true).astype(int), rp[sig]))
            except Exception:
                out["sign_auc"] = float("nan")
    return out


def weight_correlation(w_true: Tensor, w_pred: Tensor, mask: Tensor) -> float:
    """Correlación de Pearson entre pesos verdaderos y recuperados sobre el soporte.

    Solo se comparan las entradas donde ``mask`` es verdadera (las aristas que el modelo
    puede aprender); las entradas fuera de la máscara son cero por construcción y no
    deben inflar la correlación.
    """
    support = mask.to(torch.bool)
    if not bool(support.any()):
        return float("nan")
    return pearson_corr(w_true[support], w_pred[support])
