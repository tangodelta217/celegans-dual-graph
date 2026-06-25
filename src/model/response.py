"""Estadístico de respuesta por par (modelo de observación reutilizado para el objetivo del atlas).

El objetivo del atlas es PROCESADO: por cada neurona estimulada `i` se mide un estadístico de
respuesta de calcio en cada otra neurona `j` (amplitud con signo, tipo ⟨ΔF/F₀⟩ del paper). Este
módulo reproduce ese forward con la dinámica del modelo: estimula cada neurona, desenrolla,
y colapsa la traza de **calcio** `c` (no la tasa cruda `v`) a un escalar por par.

Convención W[fuente=estímulo, destino=respuesta]: `R[i, j]` = respuesta de `j` al estimular `i`,
coherente con `A_chem` y el `atlas_target` (ya transpuesto a esta convención).
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.model.dynamics import DualGraphDynamics


def build_atlas_stimulus(n: int, n_steps: int, onset: int, duration: int,
                         amplitude: float = 1.0, device: str | torch.device = "cpu") -> Tensor:
    """Estímulos tipo atlas: un trial por neurona, pulso conocido en la neurona estimulada.

    Devuelve `u_seq` ``[N, n_steps, N]`` donde el trial `i` estimula la neurona `i`.
    """
    u = torch.zeros(n, n_steps, n, device=device)
    for i in range(n):
        u[i, onset:onset + duration, i] = amplitude
    return u


def response_statistic(model: DualGraphDynamics, u_seq: Tensor, window: tuple[int, int]) -> Tensor:
    """Estadístico de respuesta `R` ``[N, N]`` (amplitud con signo) desde la dinámica del modelo.

    `R[i, j]` = media temporal de la señal de calcio observada `c_j` en la ventana `window`
    cuando se estimula `i` (desde reposo, baseline ≈ 0). Es la transformada de calcio aplicada
    a la dinámica — comparable directamente con el `dFF` del atlas.
    """
    c = model(u_seq)["c"]                       # [N, T, N]
    t0, t1 = window
    return c[:, t0:t1, :].mean(dim=1)           # R[i, j]


def response_statistic_temporal(model: DualGraphDynamics, u_seq: Tensor, window: tuple[int, int],
                                dt: float) -> tuple[Tensor, Tensor]:
    """Amplitud `R` y **escala temporal** `Tau` por par (Fase 3: la firma peptidérgica es lenta).

    `R[i,j]` = amplitud (media de `c_j` en ventana). `Tau[i,j]` = escala integral (centro de masa
    de ``|c_j(t)|`` en la ventana, en segundos) = ``∫ t|c| / ∫|c|``. El canal lento (`tau_pep≫tau`)
    alarga `Tau` en los pares mediados por péptidos: ahí debe vivir el efecto del grafo dual.
    Diferenciable. Misma definición para generar (control sintético) y predecir.
    """
    c = model(u_seq)["c"]                        # [N, T, N]
    t0, t1 = window
    seg = c[:, t0:t1, :]                         # [N, W, N]
    amp = seg.mean(dim=1)
    aseg = seg.abs()
    w = t1 - t0
    tgrid = (torch.arange(w, device=c.device, dtype=c.dtype) * dt).reshape(1, w, 1)
    denom = aseg.sum(dim=1).clamp_min(1e-8)
    tau = (aseg * tgrid).sum(dim=1) / denom
    return amp, tau
