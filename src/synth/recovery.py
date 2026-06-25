"""Prueba de recuperación de pesos: ajusta un modelo fresco a los datos sintéticos.

Es la "puerta del gusano sintético" de la Fase 0. Dado un :class:`SyntheticWorm`, se
construye un modelo NUEVO con las MISMAS máscaras y los MISMOS parámetros no-peso fijos
(tau, tau_pep, tau_ca, alpha, dt, phi), pero con pesos inicializados al azar, y se
ajusta por descenso de gradiente para reconstruir las observaciones. Luego se mide la
correlación entre los pesos recuperados y los verdaderos sobre el soporte de cada máscara.

Dos niveles (decisión de la sesión):
  - Nivel A ('voltage'): se observa el estado latente ``v`` directamente, SIN la capa de
    observación de calcio. Aísla que la maquinaria de ajuste por gradiente funciona.
    Criterio: corr > 0.95 en los tres pesos.
  - Nivel B ('calcium'): se observa ``c`` a través del modelo de calcio (caso realista).
    Criterio: corr > 0.95 en W_chem y W_gap; W_pep con umbral más laxo (>0.8) y caracterizado.

Notas sobre identificabilidad / "inverse crime":
  En Fase 0 generamos y ajustamos con el MISMO simulador a propósito: el objetivo es
  validar el optimizador, la pérdida y el grafo de gradiente, no la robustez a
  mis-especificación. Por eso NO se añaden L1 ni prior de signo aquí (esas regularizan
  hacia cero y sesgarían la correlación); la dispersión real se trata en Fase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from src.eval.metrics import weight_correlation
from src.model.dynamics import DualGraphDynamics, _softplus_inverse
from src.synth.generator import SyntheticWorm
from src.utils.seed import set_seed


@dataclass
class RecoveryResult:
    """Resultado de una corrida de recuperación."""

    observe: str                 # 'voltage' | 'calcium'
    corr_chem: float
    corr_gap: float
    corr_pep: float
    final_loss: float
    n_steps: int
    seed: int
    loss_history: list[float]

    def as_dict(self) -> dict[str, float]:
        return {
            "corr_chem": self.corr_chem,
            "corr_gap": self.corr_gap,
            "corr_pep": self.corr_pep,
            "final_loss": self.final_loss,
        }


def recover_weights(
    worm: SyntheticWorm,
    observe: str = "voltage",
    n_steps: int = 6000,
    lr: float = 5e-2,
    weight_decay: float = 0.0,
    init_scale: float = 1e-2,
    lr_schedule: str = "cosine",
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 0,
) -> RecoveryResult:
    """Ajusta un modelo fresco a las observaciones del gusano y mide la recuperación.

    Parameters
    ----------
    observe : 'voltage' (Nivel A) o 'calcium' (Nivel B).
    n_steps : iteraciones de optimización (full-batch sobre todos los trials del atlas).
    lr_schedule : 'cosine' (decaimiento de lr -> 0; afina el ajuste y evita el
        estancamiento con lr fijo) o 'constant'.
    """
    if observe not in ("voltage", "calcium"):
        raise ValueError("observe debe ser 'voltage' o 'calcium'")
    if lr_schedule not in ("cosine", "constant"):
        raise ValueError("lr_schedule debe ser 'cosine' o 'constant'")
    set_seed(seed)
    cfg = worm.config
    graph = worm.graph.to(device)

    model = DualGraphDynamics(
        graph, dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep, tau_ca=cfg.tau_ca,
        alpha=cfg.alpha, nonlinearity=cfg.nonlinearity, use_peptidergic=True, use_gap=True,
    ).to(device)

    # Init pequeño aleatorio en el soporte de cada máscara (rompe simetría).
    # Para el gap con softplus, init en bruto tal que softplus(raw) ~ init_scale
    # (pesos efectivos pequeños => dinámica inicial estable, gradientes sanos; un
    # raw_gap~0 daría softplus(0)~0.69, un gap inicial enorme que satura la dinámica).
    with torch.no_grad():
        model.raw_chem.normal_(0.0, init_scale)
        model.raw_pep.normal_(0.0, init_scale)
        model.bias.zero_()
        if model.nonneg_gap:
            base = float(_softplus_inverse(torch.tensor(init_scale)))
            model.raw_gap.normal_(0.0, init_scale).add_(base)
        else:
            model.raw_gap.normal_(0.0, init_scale)

    u = worm.atlas_u.to(device)
    target = (worm.atlas_v if observe == "voltage" else worm.atlas_c).to(device)
    target_key = "v" if observe == "voltage" else "c"

    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=n_steps)
        if lr_schedule == "cosine" else None
    )
    history: list[float] = []
    for it in range(n_steps):
        optim.zero_grad()
        pred = model(u)[target_key]
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optim.step()
        if scheduler is not None:
            scheduler.step()
        history.append(float(loss.detach()))
        if log_every and (it % log_every == 0 or it == n_steps - 1):
            print(f"[recover/{observe}] it={it:5d}  loss={float(loss):.3e}")

    with torch.no_grad():
        corr_chem = weight_correlation(worm.w_chem_true.to(device), model.w_chem, graph.a_chem)
        corr_gap = weight_correlation(worm.w_gap_true.to(device), model.w_gap, graph.a_gap)
        corr_pep = weight_correlation(worm.w_pep_true.to(device), model.w_pep, graph.a_pep)

    return RecoveryResult(
        observe=observe, corr_chem=corr_chem, corr_gap=corr_gap, corr_pep=corr_pep,
        final_loss=history[-1] if history else float("nan"),
        n_steps=n_steps, seed=seed, loss_history=history,
    )
