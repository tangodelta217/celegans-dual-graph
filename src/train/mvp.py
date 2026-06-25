"""Entrenamiento de la MVP anatómica (Fase 2) + baselines, sobre el objetivo procesado del atlas.

Modelo PREDICTIVO (no mecanístico): se evalúa por **predicción de pares held-out** (signo+amplitud),
no por recuperación de pesos (subdeterminados). Forward = estadístico de respuesta por par
(`response_statistic`); pérdida ponderada (4-cat + rebalanceo de clases). Split por pares.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from src.model.dynamics import DualGraphDynamics, _softplus_inverse
from src.model.graph import ConnectomeGraph
from src.model.response import build_atlas_stimulus, response_statistic
from src.train.loss import response_loss
from src.utils.seed import set_seed


@dataclass
class StimSpec:
    n_steps: int = 60
    onset: int = 2
    duration: int = 20
    amplitude: float = 1.0
    dt: float = 0.5
    tau: float = 1.0
    tau_pep: float = 8.0
    tau_ca: float = 2.5
    alpha: float = 1.0

    @property
    def window(self):
        return (self.onset, self.n_steps)


def pair_split(category: Tensor, test_frac: float = 0.2, val_frac: float = 0.0,
               seed: int = 0) -> dict:
    """Split por PARES de los medidos (held-out de pares, no de tiempo). Sin fuga de test."""
    n = category.shape[0]
    off = ~torch.eye(n, dtype=torch.bool)
    measured = (category > 0) & off
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(n, n, generator=g)
    test = measured & (r < test_frac)
    val = measured & (r >= test_frac) & (r < test_frac + val_frac)
    train = measured & ~test & ~val
    return {"train": train, "val": val, "test": test}


def init_w_chem_from_prior(a_chem_count: Tensor, sign_prior: Tensor, scale: float = 0.3) -> Tensor:
    """Init de raw_chem ∝ conteo de sinapsis × signo del prior (CeNGEN) de la neurona FUENTE."""
    c = a_chem_count.to(torch.float32)
    cmax = c.max()
    cnorm = c / cmax if cmax > 0 else c
    return cnorm * sign_prior.to(torch.float32).reshape(-1, 1) * scale   # signo por fila=fuente


def train_response_model(graph: ConnectomeGraph, target_amp: Tensor, category: Tensor,
                         train_mask: Tensor, stim: StimSpec, *, w_chem_init: Tensor | None = None,
                         n_steps: int = 2000, lr: float = 1e-2, weight_decay: float = 1e-4,
                         grad_clip: float = 1.0, init_scale: float = 1e-2, seed: int = 0,
                         device: str = "cpu") -> tuple:
    """Entrena un modelo anatómico (use_peptidergic=False) al estadístico en los pares de train.

    AdamW + grad_clip + weight_decay para estabilidad: al ajustar un modelo de tasa a amplitudes
    reales (objetivo mis-especificado), los pesos pueden crecer hasta desestabilizar el Euler;
    se recorta el gradiente y se conserva el mejor estado por pérdida de entrenamiento.
    """
    set_seed(seed)
    graph = graph.to(device)
    target_amp = target_amp.to(device)
    train_cat = category.clone().to(device)
    train_cat[~train_mask.to(device)] = 0   # solo pares de train en la pérdida

    model = DualGraphDynamics(graph, dt=stim.dt, tau=stim.tau, tau_pep=stim.tau_pep,
                              tau_ca=stim.tau_ca, alpha=stim.alpha,
                              use_peptidergic=False, use_gap=True, nonneg_gap=True).to(device)
    with torch.no_grad():
        if w_chem_init is not None:
            model.raw_chem.copy_(w_chem_init.to(device))
        else:
            model.raw_chem.normal_(0.0, init_scale)
        model.bias.zero_()
        model.raw_gap.normal_(0.0, init_scale).add_(float(_softplus_inverse(torch.tensor(init_scale))))

    n = graph.n
    u = build_atlas_stimulus(n, stim.n_steps, stim.onset, stim.duration, stim.amplitude, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=n_steps)
    best_loss, best_state = float("inf"), None
    for _ in range(n_steps):
        optim.zero_grad()
        r_pred = response_statistic(model, u, stim.window)
        loss = response_loss(r_pred, target_amp, train_cat)
        if not torch.isfinite(loss):
            break   # diverged: conserva el mejor estado previo
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()
        sched.step()
        lv = float(loss.detach())
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        r_pred = response_statistic(model, u, stim.window)
    return model, r_pred.detach(), best_loss


def dense_graph(n: int, a_gap: Tensor, a_pep: Tensor, sign_prior: Tensor) -> ConnectomeGraph:
    """Grafo con A_chem DENSA (sin máscara) para el baseline RNN no restringido."""
    full = ~torch.eye(n, dtype=torch.bool)
    return ConnectomeGraph(a_chem=full, a_gap=a_gap, a_pep=a_pep, sign_prior=sign_prior)


# ---------- baselines triviales (deterministas) ----------
def baseline_linear(target_amp: Tensor, train_mask: Tensor, test_mask: Tensor,
                    features: list[Tensor]) -> Tensor:
    """Regresión lineal de la amplitud sobre features anatómicas por par (predice [N,N])."""
    ta = target_amp.cpu().numpy()
    tr = train_mask.cpu().numpy().astype(bool)
    X_cols = [f.cpu().numpy()[tr] for f in features] + [np.ones(tr.sum())]
    X = np.stack(X_cols, 1)
    beta, *_ = np.linalg.lstsq(X, ta[tr], rcond=None)
    n = target_amp.shape[0]
    Xall = np.stack([f.cpu().numpy().reshape(-1) for f in features] + [np.ones(n * n)], 1)
    pred = (Xall @ beta).reshape(n, n)
    return torch.from_numpy(pred)


def baseline_mean(target_amp: Tensor, train_mask: Tensor) -> Tensor:
    """Predice la media de amplitud de los pares de train (predictor trivial)."""
    m = float(target_amp[train_mask].mean())
    return torch.full_like(target_amp, m)
