"""Experimento titular (Fase 3): anatómico vs dual(A_pep real) vs dual(A_pep aleatoria ensemble).

Tras los controles, la comparación de H1 es **real-vs-random** (estructura biológica de A_pep vs
aleatoria de mismo grado dirigido), que aísla la biología de la mera capacidad. anatómico-vs-dual
se reporta solo DESCRIPTIVAMENTE (está confundida por capacidad). Objetivo: amplitud+signo
(canal estructural; temporal descartado por uninformativo, CV~0.1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src.eval.metrics import atlas_prediction_metrics
from src.eval.null_models import directed_degree_preserving, directed_erdos_renyi
from src.model.graph import ConnectomeGraph
from src.model.response import build_atlas_stimulus, response_statistic_temporal
from src.train.dual import train_dual, _wireless_amp_corr
from src.train.mvp import StimSpec, pair_split

# H1 = real-vs-random: dual_real y dual_random comparten A_chem, así que SOLO difieren en los
# pares INALÁMBRICOS (A_pep candidato, A_chem=0). Ese es el discriminador; usar todos los
# significativos diluye la señal con pares químicos idénticos para ambos.
_PRIMARY = "amp_corr_sig_wireless"
_METRICS = ["amp_corr_sig_wireless", "amp_corr_significant", "sign_auc", "inhib_recall"]


def graph_with_apep(graph: ConnectomeGraph, a_pep_bool: np.ndarray | Tensor) -> ConnectomeGraph:
    ap = a_pep_bool if isinstance(a_pep_bool, Tensor) else torch.from_numpy(a_pep_bool)
    return ConnectomeGraph(a_chem=graph.a_chem, a_gap=graph.a_gap, a_pep=ap.bool(),
                           sign_prior=graph.sign_prior)


def make_synth_dual_target(worm, stim: StimSpec, c_frac=0.30, sig_quantile=0.95, seed=0) -> tuple:
    """Objetivo sintético (amplitud) desde el modelo VERDADERO (incluye estructura A_pep real)."""
    from src.synth.recovery_statistic import _true_model
    cfg = worm.config
    gen = _true_model(worm)
    gen.use_peptidergic = cfg.pep_scale > 0
    u = build_atlas_stimulus(cfg.n_neurons, cfg.n_steps, cfg.stim_onset, cfg.stim_duration, cfg.stim_amplitude)
    with torch.no_grad():
        amp, _ = response_statistic_temporal(gen, u, stim.window, stim.dt)
    n = cfg.n_neurons
    off = ~torch.eye(n, dtype=torch.bool)
    absA = amp.abs()
    g = torch.Generator().manual_seed(seed)
    meas = off & (torch.rand(n, n, generator=g) >= c_frac)
    a = meas & (absA >= torch.quantile(absA[meas], sig_quantile))
    rest = meas & ~a
    b1 = rest & (absA < torch.quantile(absA[rest], 0.5))
    b2 = rest & ~b1
    category = torch.zeros(n, n, dtype=torch.long)
    category[a], category[b1], category[b2] = 1, 2, 3
    return amp, category


def _nan_tau(n, device="cpu"):
    return torch.full((n, n), float("nan"), device=device)


def _equivalence_stats(adv: np.ndarray, sesoi: float | None, n_boot: int = 10000,
                       boot_seed: int = 12345, alpha: float = 0.05) -> dict:
    """CI bootstrap (percentil) del Δ pareado y, si hay SESOI, TOST de equivalencia ±delta.

    TOST: equivalencia concluida si max(p_lower, p_upper) < alpha, donde
      p_lower prueba H0: mu <= -delta  (t=(x̄+δ)/se, sf)
      p_upper prueba H0: mu >= +delta  (t=(x̄-δ)/se, cdf)
    Convierte un "no significativo" en una afirmación POSITIVA: |efecto| < delta.
    """
    from scipy import stats
    out: dict = {}
    if adv.size >= 2:
        rng = np.random.default_rng(boot_seed)
        boots = np.array([rng.choice(adv, size=adv.size, replace=True).mean() for _ in range(n_boot)])
        out["bootstrap_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        if sesoi is not None and adv.std(ddof=1) > 0:
            se = adv.std(ddof=1) / np.sqrt(adv.size)
            df = adv.size - 1
            mean = float(adv.mean())
            p_lower = float(stats.t.sf((mean + sesoi) / se, df))   # H0: mu <= -delta
            p_upper = float(stats.t.cdf((mean - sesoi) / se, df))  # H0: mu >= +delta
            out["tost"] = {"sesoi": sesoi, "p_lower": p_lower, "p_upper": p_upper,
                           "tost_p": max(p_lower, p_upper),
                           "equivalence": bool(max(p_lower, p_upper) < alpha)}
    return out


def run_titular(graph: ConnectomeGraph, amp_tgt: Tensor, category: Tensor, splits, stim: StimSpec, *,
                w_chem_init=None, include_anat=True, n_random=5, rand_seed0=1000, lam_l1=1e-3,
                n_steps=2000, device="cpu", checkpoint_path=None, sesoi=None, null_fn=None) -> dict:
    """Entrena anatómico (opcional), dual-real y un ENSEMBLE de dual-aleatorios; tests pareados.

    H1 = real-vs-random (pareado por semilla: dual_real − media del ensemble aleatorio).
    Descriptivo = anatómico-vs-dual_real. Con `checkpoint_path`, cachea cada (semilla, modelo)
    en disco y reanuda saltándose lo ya hecho (robusto a muertes del proceso).

    `null_fn(a_pep_np, seed)` es la función de aleatorización del ensemble nulo. Por defecto
    `directed_degree_preserving` (el nulo CONGELADO del titular). El diagnóstico de
    identificabilidad (Fase 3) la sustituye por `directed_erdos_renyi` (nulo más débil).
    """
    import json
    import os
    from scipy import stats
    if null_fn is None:
        null_fn = directed_degree_preserving
    n = graph.n
    tau_nan = _nan_tau(n, device)
    a_pep_np = graph.a_pep.cpu().numpy()
    rand_graphs = [graph_with_apep(graph, null_fn(a_pep_np, seed=rand_seed0 + k))
                   for k in range(n_random)]

    a_chem_f = graph.a_chem.float().cpu()
    ckpt = {}
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = json.loads(Path(checkpoint_path).read_text())

    def fit_cached(key, g, use_pep, seed):
        if key in ckpt:
            return ckpt[key]
        _, amp_p, _ = train_dual(g, amp_tgt, tau_nan, category, splits[seed]["train"], stim,
                                 use_peptidergic=use_pep, w_chem_init=w_chem_init, lam_temp=0.0,
                                 lam_l1=(lam_l1 if use_pep else 0.0), n_steps=n_steps, seed=seed, device=device)
        te = splits[seed]["test"]
        m = atlas_prediction_metrics(amp_p.cpu(), amp_tgt, category, te)
        m["amp_corr_sig_wireless"] = _wireless_amp_corr(amp_p.cpu(), amp_tgt, category, te, a_chem_f)
        ckpt[key] = m
        if checkpoint_path:
            Path(checkpoint_path).write_text(json.dumps(ckpt, default=str))
        return m

    rows = {"anatomico": [], "dual_real": [], "dual_random_mean": []}
    per_seed_real_adv = []   # dual_real − media(random) en la métrica primaria, por semilla
    for seed in range(len(splits)):
        if include_anat:
            rows["anatomico"].append(fit_cached(f"{seed}:anat", graph, False, seed))
        m_real = fit_cached(f"{seed}:real", graph, True, seed)
        rows["dual_real"].append(m_real)
        m_rand = [fit_cached(f"{seed}:rand{k}", rand_graphs[k], True, seed) for k in range(n_random)]
        rand_primary = np.array([m.get(_PRIMARY, np.nan) for m in m_rand])
        rows["dual_random_mean"].append({k: float(np.nanmean([m.get(k, np.nan) for m in m_rand])) for k in _METRICS})
        per_seed_real_adv.append(m_real.get(_PRIMARY, np.nan) - float(np.nanmean(rand_primary)))

    def agg(name, k):
        v = [m.get(k, np.nan) for m in rows[name]]
        v = [x for x in v if x == x]
        return (float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0)) if v else (float("nan"), 0.0)

    table = {name: {k: agg(name, k) for k in _METRICS} for name in rows if rows[name]}

    adv = np.array([x for x in per_seed_real_adv if x == x])
    h1 = {"metric": _PRIMARY, "real_minus_random_mean": float(adv.mean()) if adv.size else float("nan"),
          "n": int(adv.size)}
    if adv.size >= 2 and adv.std() > 0:
        h1["ttest_p"] = float(stats.ttest_1samp(adv, 0.0).pvalue)
        try:
            h1["wilcoxon_p"] = float(stats.wilcoxon(adv).pvalue)
        except Exception:
            h1["wilcoxon_p"] = float("nan")
    h1.update(_equivalence_stats(adv, sesoi))
    # descriptivo anat vs dual_real (pareado)
    desc = None
    if include_anat:
        a = np.array([m.get(_PRIMARY, np.nan) for m in rows["dual_real"]])
        b = np.array([m.get(_PRIMARY, np.nan) for m in rows["anatomico"]])
        ok = np.isfinite(a) & np.isfinite(b)
        desc = {"dual_minus_anat": float((a[ok] - b[ok]).mean()) if ok.any() else float("nan"), "n": int(ok.sum())}
    return {"table": table, "H1_real_vs_random": h1, "descriptive_anat_vs_dual": desc,
            "per_seed_real_adv": per_seed_real_adv}
