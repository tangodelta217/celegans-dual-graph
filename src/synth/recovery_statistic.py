"""Puerta sintética por ESTADÍSTICO PROCESADO (formulación EXACTA de la MVP).

A diferencia de `recovery.py` (que valida el ajuste sobre trazas [K,T,N] — check de maquinaria),
aquí se valida lo que hace el modelo real de Fase 2: estimular cada neurona, extraer el
ESTADÍSTICO de respuesta por par (amplitud con signo, vía la transformada de calcio) y ajustar
los pesos para recuperarlos con la **pérdida ponderada exacta** (4-cat + doble rebalanceo).

El objetivo sintético reproduce un desbalance parecido al del atlas (~mayoría de ceros + sesgo
excit:inhib) para validar que la pérdida ponderada permite recuperar la estructura en vez de
colapsar a cero. Si la recuperación falla aquí (datos limpios), es un hallazgo de
identificabilidad de la FORMULACIÓN de la MVP — a reportar antes de entrenar con datos reales.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from src.eval.metrics import weight_correlation
from src.model.dynamics import DualGraphDynamics, _softplus_inverse
from src.model.response import build_atlas_stimulus, response_statistic
from src.synth.generator import SyntheticWorm
from src.train.loss import effective_weights, response_loss
from src.utils.seed import set_seed


@dataclass
class StatGateResult:
    """Resultado del gate por estadístico procesado (métrica real = predicción held-out).

    NOTA de identificabilidad: bajo la escasez realista del atlas (~3% de pares significativos),
    la RECUPERACIÓN de pesos está subdeterminada (`corr_chem/gap` ~0 aunque la pérdida baje), pero
    no es el objetivo de la MVP. La métrica real es la PREDICCIÓN de pares held-out (signo+amplitud),
    que sí generaliza. (Con R completo sin enmascarar, la recuperación de pesos es ~1.0 → el
    forward+pérdida son correctos.)
    """
    heldout_amp_corr: float
    heldout_sign_acc: float
    train_amp_corr: float
    corr_chem: float          # diagnóstico (subdeterminado bajo escasez)
    corr_gap: float           # diagnóstico
    final_loss: float
    n_test_significant: int
    imbalance: dict
    n_steps: int
    seed: int


def _true_model(worm: SyntheticWorm) -> DualGraphDynamics:
    cfg = worm.config
    m = DualGraphDynamics(worm.graph, dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep,
                          tau_ca=cfg.tau_ca, alpha=cfg.alpha, nonlinearity=cfg.nonlinearity,
                          use_peptidergic=False, use_gap=True, nonneg_gap=True)
    m.set_true_weights(worm.w_chem_true, worm.w_gap_true, worm.w_pep_true, worm.bias_true)
    return m


def make_statistic_target(worm: SyntheticWorm, c_frac: float = 0.30,
                          sig_quantile: float = 0.95, seed: int = 0) -> dict:
    """Genera el objetivo por par (R_true) + máscara de 4 categorías (a/b1/b2/c) con desbalance."""
    cfg = worm.config
    window = (cfg.stim_onset, cfg.n_steps)
    gen = _true_model(worm)
    u = build_atlas_stimulus(cfg.n_neurons, cfg.n_steps, cfg.stim_onset, cfg.stim_duration,
                             cfg.stim_amplitude)
    with torch.no_grad():
        R = response_statistic(gen, u, window)         # [N, N] objetivo verdadero
    n = cfg.n_neurons
    off = ~torch.eye(n, dtype=torch.bool)
    absR = R.abs()
    g = torch.Generator().manual_seed(seed)
    not_measured = (torch.rand(n, n, generator=g) < c_frac) & off
    measured = off & ~not_measured

    sig_thr = torch.quantile(absR[measured], sig_quantile)
    a = measured & (absR >= sig_thr)
    rest = measured & ~a
    b1_thr = torch.quantile(absR[rest], 0.5) if rest.any() else torch.tensor(0.0)
    b1 = rest & (absR < b1_thr)
    b2 = rest & (absR >= b1_thr)

    category = torch.zeros(n, n, dtype=torch.long)     # 0 = c
    category[a], category[b1], category[b2] = 1, 2, 3
    imbalance = dict(
        a=int(a.sum()), b1=int(b1.sum()), b2=int(b2.sum()), c=int(not_measured.sum()),
        a_excit=int((R[a] > 0).sum()), a_inhib=int((R[a] < 0).sum()),
        frac_zero=float(((b1 | b2).sum()) / measured.sum()),
    )
    return dict(R_true=R, category=category, imbalance=imbalance)


def _corr(x: Tensor, y: Tensor) -> float:
    x, y = x.double(), y.double()
    if x.numel() < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def recover_and_predict(worm: SyntheticWorm, target: dict, test_frac: float = 0.20,
                        split_seed: int = 7, n_steps: int = 3000, lr: float = 5e-2,
                        init_scale: float = 1e-2, seed: int = 0, device: str = "cpu") -> StatGateResult:
    """Gate de la MVP: split por pares, ajusta en train, **predice pares held-out** (signo+amplitud).

    Ajusta un modelo anatómico fresco al estadístico de los pares de entrenamiento con la pérdida
    ponderada exacta y evalúa la predicción sobre los pares held-out (no vistos).
    """
    set_seed(seed)
    cfg = worm.config
    graph = worm.graph.to(device)
    R_true = target["R_true"].to(device)
    category = target["category"].to(device)
    n = cfg.n_neurons
    off = ~torch.eye(n, dtype=torch.bool, device=device)

    # split por pares: held-out de los MEDIDOS
    measured = category > 0
    gsp = torch.Generator().manual_seed(split_seed)
    test = measured & (torch.rand(n, n, generator=gsp).to(device) < test_frac)
    train_cat = category.clone()
    train_cat[test] = 0   # excluir test del entrenamiento

    model = DualGraphDynamics(graph, dt=cfg.dt, tau=cfg.tau, tau_pep=cfg.tau_pep, tau_ca=cfg.tau_ca,
                              alpha=cfg.alpha, nonlinearity=cfg.nonlinearity,
                              use_peptidergic=False, use_gap=True, nonneg_gap=True).to(device)
    with torch.no_grad():
        model.raw_chem.normal_(0.0, init_scale)
        model.bias.zero_()
        model.raw_gap.normal_(0.0, init_scale).add_(float(_softplus_inverse(torch.tensor(init_scale))))

    u = build_atlas_stimulus(n, cfg.n_steps, cfg.stim_onset, cfg.stim_duration,
                             cfg.stim_amplitude, device=device)
    window = (cfg.stim_onset, cfg.n_steps)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=n_steps)
    loss_val = float("nan")
    for _ in range(n_steps):
        optim.zero_grad()
        R_pred = response_statistic(model, u, window)
        loss = response_loss(R_pred, R_true, train_cat)
        loss.backward()
        optim.step()
        sched.step()
        loss_val = float(loss.detach())

    with torch.no_grad():
        R_pred = response_statistic(model, u, window)
        train_mask = measured & ~test
        test_a = test & (category == 1)
        heldout_amp = _corr(R_pred[test], R_true[test])
        train_amp = _corr(R_pred[train_mask], R_true[train_mask])
        sign_acc = (float((torch.sign(R_pred[test_a]) == torch.sign(R_true[test_a])).float().mean())
                    if bool(test_a.any()) else float("nan"))
        cc = weight_correlation(worm.w_chem_true.to(device), model.w_chem, graph.a_chem)
        cg = weight_correlation(worm.w_gap_true.to(device), model.w_gap, graph.a_gap)

    return StatGateResult(
        heldout_amp_corr=heldout_amp, heldout_sign_acc=sign_acc, train_amp_corr=train_amp,
        corr_chem=cc, corr_gap=cg, final_loss=loss_val, n_test_significant=int(test_a.sum()),
        imbalance=target["imbalance"], n_steps=n_steps, seed=seed)
