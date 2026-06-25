"""Grafo dual (Fase 3): entrenamiento con objetivo amplitud+signo+ESCALA TEMPORAL y L1 sobre W_pep.

La firma de la capa peptidérgica es su escala temporal lenta (`tau_pep ≫ tau`); por eso el
objetivo incluye la escala temporal por par. `train_dual` entrena el modelo anatómico
(`use_peptidergic=False`) o el dual (`True`, con L1 sobre `W_pep`). `compare_anat_dual` corre la
comparación pareada (mismos splits) usada en los controles sintéticos y en el titular.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from src.eval.metrics import atlas_prediction_metrics, pearson_corr
from src.model.dynamics import DualGraphDynamics, _softplus_inverse
from src.model.graph import ConnectomeGraph
from src.model.response import build_atlas_stimulus, response_statistic_temporal
from src.train.loss import response_loss
from src.train.mvp import StimSpec
from src.utils.seed import set_seed


def dual_loss(amp_pred: Tensor, tau_pred: Tensor, amp_tgt: Tensor, tau_tgt: Tensor,
              category: Tensor, w_pep: Tensor, lam_temp: float, lam_l1: float,
              tau_var: float) -> Tensor:
    """Pérdida = amplitud (ponderada 4-cat) + escala temporal (en signif.) + L1 sobre W_pep."""
    loss = response_loss(amp_pred, amp_tgt, category)
    a = (category == 1) & torch.isfinite(tau_tgt)
    if lam_temp > 0 and bool(a.any()):
        loss = loss + lam_temp * ((tau_pred[a] - tau_tgt[a]) ** 2).mean() / (tau_var + 1e-8)
    if lam_l1 > 0:
        loss = loss + lam_l1 * w_pep.abs().sum()
    return loss


def train_dual(graph: ConnectomeGraph, amp_tgt: Tensor, tau_tgt: Tensor, category: Tensor,
               train_mask: Tensor, stim: StimSpec, *, use_peptidergic: bool,
               w_chem_init: Tensor | None = None, lam_temp: float = 0.5, lam_l1: float = 1e-3,
               n_steps: int = 2500, lr: float = 1e-2, weight_decay: float = 1e-4,
               grad_clip: float = 1.0, init_scale: float = 1e-2, seed: int = 0,
               device: str = "cpu") -> tuple:
    """Entrena el modelo (anatómico o dual) al objetivo amplitud+temporal en los pares de train."""
    set_seed(seed)
    graph = graph.to(device)
    amp_tgt = amp_tgt.to(device); tau_tgt = tau_tgt.to(device)
    train_cat = category.clone().to(device); train_cat[~train_mask.to(device)] = 0
    a_train = (train_cat == 1) & torch.isfinite(tau_tgt)
    tau_var = float(tau_tgt[a_train].var()) if bool(a_train.any()) else 1.0

    model = DualGraphDynamics(graph, dt=stim.dt, tau=stim.tau, tau_pep=stim.tau_pep,
                              tau_ca=stim.tau_ca, alpha=stim.alpha,
                              use_peptidergic=use_peptidergic, use_gap=True, nonneg_gap=True).to(device)
    with torch.no_grad():
        if w_chem_init is not None:
            model.raw_chem.copy_(w_chem_init.to(device))
        else:
            model.raw_chem.normal_(0.0, init_scale)
        model.bias.zero_()
        model.raw_gap.normal_(0.0, init_scale).add_(float(_softplus_inverse(torch.tensor(init_scale))))
        if use_peptidergic:
            model.raw_pep.normal_(0.0, init_scale)

    u = build_atlas_stimulus(graph.n, stim.n_steps, stim.onset, stim.duration, stim.amplitude, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=n_steps)
    best, best_state = float("inf"), None
    for _ in range(n_steps):
        optim.zero_grad()
        amp_p, tau_p = response_statistic_temporal(model, u, stim.window, stim.dt)
        loss = dual_loss(amp_p, tau_p, amp_tgt, tau_tgt, train_cat, model.w_pep, lam_temp, lam_l1, tau_var)
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step(); sched.step()
        lv = float(loss.detach())
        if lv < best:
            best, best_state = lv, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        amp_p, tau_p = response_statistic_temporal(model, u, stim.window, stim.dt)
    return model, amp_p.detach(), tau_p.detach()


def _temporal_corr(tau_pred: Tensor, tau_tgt: Tensor, category: Tensor, test_mask: Tensor) -> float:
    a = (category == 1) & test_mask & torch.isfinite(tau_tgt) & torch.isfinite(tau_pred)
    if int(a.sum()) < 2:
        return float("nan")
    return pearson_corr(tau_pred[a], tau_tgt[a])


def _wireless_amp_corr(amp_pred, amp_tgt, category, test_mask, a_chem):
    """Corr de amplitud en pares significativos 'inalámbricos': A_pep candidato pero A_chem=0.

    Es el discriminador limpio del efecto peptidérgico estructural: el modelo anatómico no
    tiene arista ahí (solo vía rutas indirectas); el dual sí. Si el dual predice estos pares
    y el anatómico no, la estructura peptidérgica es distinguible vía amplitud.
    """
    w = (category == 1) & test_mask & (a_chem == 0) & torch.isfinite(amp_pred) & torch.isfinite(amp_tgt)
    if int(w.sum()) < 2:
        return float("nan")
    return pearson_corr(amp_pred[w], amp_tgt[w])


def compare_anat_dual(graph, amp_tgt, tau_tgt, category, splits, stim, *, w_chem_init=None,
                      lam_temp=0.5, lam_l1=1e-3, n_steps=2500, device="cpu", a_chem=None) -> dict:
    """Comparación pareada anatómico vs dual sobre `splits` (lista de máscaras train/test por semilla)."""
    from scipy import stats
    rows = {"anatomico": [], "dual": []}
    for seed, sp in enumerate(splits):
        tr, te = sp["train"], sp["test"]
        for name, use_pep in (("anatomico", False), ("dual", True)):
            _, amp_p, tau_p = train_dual(graph, amp_tgt, tau_tgt, category, tr, stim,
                                         use_peptidergic=use_pep, w_chem_init=w_chem_init,
                                         lam_temp=lam_temp, lam_l1=(lam_l1 if use_pep else 0.0),
                                         n_steps=n_steps, seed=seed, device=device)
            m = atlas_prediction_metrics(amp_p.cpu(), amp_tgt, category, te)
            m["temporal_corr_sig"] = _temporal_corr(tau_p.cpu(), tau_tgt, category, te)
            if a_chem is not None:
                m["amp_corr_sig_wireless"] = _wireless_amp_corr(amp_p.cpu(), amp_tgt, category, te, a_chem)
            rows[name].append(m)

    def paired(metric):
        a = np.array([m.get(metric, np.nan) for m in rows["dual"]])
        b = np.array([m.get(metric, np.nan) for m in rows["anatomico"]])
        ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
        out = {"dual_mean": float(a.mean()) if a.size else float("nan"),
               "anat_mean": float(b.mean()) if b.size else float("nan"),
               "mean_diff_dual_minus_anat": float((a - b).mean()) if a.size else float("nan"), "n": int(ok.sum())}
        if ok.sum() >= 2 and (a - b).std() > 0:
            out["ttest_rel_p"] = float(stats.ttest_rel(a, b).pvalue)
            try:
                out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
            except Exception:
                out["wilcoxon_p"] = float("nan")
        return out

    mets = ["amp_corr_significant", "amp_corr_sig_wireless", "sign_auc", "inhib_recall", "temporal_corr_sig"]
    return {"per_seed": rows, "paired": {k: paired(k) for k in mets}}
