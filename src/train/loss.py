"""Pérdida del objetivo procesado del atlas (núcleo de la MVP).

Solo pares MEDIDOS (excluye categoría c). Combina:
  - confianza por 4 categorías: peso base a=1, b1=1, b2=`w_b2` (bajo);
  - doble rebalanceo de clases (que el modelo aprenda estructura, no prediga cero):
    las tres clases {a-excitatorio, a-inhibitorio, cero(b1+b2)} reciben el MISMO peso total
    (normalizando cada grupo a suma 1). Esto corrige a la vez el 97% de ~ceros y el ~6:1
    excit:inhib, manteniendo b2 atenuado respecto a b1 DENTRO del grupo cero.

Categorías (atlas_target['category']): 0=c (no medido), 1=a, 2=b1, 3=b2.
"""

from __future__ import annotations

import torch
from torch import Tensor

W_B2 = 0.2


def effective_weights(category: Tensor, target_amp: Tensor, w_b2: float = W_B2) -> Tensor:
    """Pesos por par [N, N]: confianza 4-cat × rebalanceo de clases (excit/inhib/cero igualadas)."""
    cat = category
    w = torch.zeros_like(target_amp, dtype=torch.float64)
    w[cat == 1] = 1.0
    w[cat == 2] = 1.0
    w[cat == 3] = w_b2
    # grupos de clase (solo sobre medidos)
    a = cat == 1
    excit = a & (target_amp > 0)
    inhib = a & (target_amp < 0)
    zero = (cat == 2) | (cat == 3)
    for grp in (excit, inhib, zero):
        s = float(w[grp].sum())
        if s > 0:
            w[grp] = w[grp] / s     # cada grupo suma 1 => igual peso total entre las tres clases
    return w


def response_loss(R_pred: Tensor, target_amp: Tensor, category: Tensor,
                  w_b2: float = W_B2) -> Tensor:
    """MSE ponderada (signo+amplitud) sobre pares medidos, con rebalanceo de clases."""
    w = effective_weights(category, target_amp, w_b2).to(R_pred.dtype)
    err2 = (R_pred - target_amp) ** 2
    denom = w.sum()
    if denom == 0:
        return (err2 * 0).sum()
    return (w * err2).sum() / denom
