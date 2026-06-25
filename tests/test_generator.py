"""Tests del generador sintético: estabilidad, identificabilidad y forma de los datos."""

import torch

from src.synth.generator import SyntheticConfig, build_worm


def test_worm_is_stable_and_finite():
    worm = build_worm(SyntheticConfig(seed=0))
    assert worm.meta["finite"], "la dinámica generada debe ser finita (régimen estable)"
    assert worm.meta["spectral_radius_fast"] <= 0.95 + 1e-4
    assert worm.meta["v_abs_max"] < 50.0  # acotado, sin explosión


def test_stability_holds_across_seeds():
    """El invariante de estabilidad (rho_fast <= objetivo, dinámica finita) debe
    cumplirse en TODAS las semillas, no solo en la 0 (regresión del bug de reescalado)."""
    fast = dict(n_steps=30, n_spontaneous=1, spontaneous_steps=30)
    for seed in range(10):
        cfg = SyntheticConfig(seed=seed, **fast)
        worm = build_worm(cfg)
        assert worm.meta["finite"], f"seed={seed} genera dinámica no finita"
        assert worm.meta["spectral_radius_fast"] <= cfg.spectral_target + 1e-6, (
            f"seed={seed} rho={worm.meta['spectral_radius_fast']:.4f} > objetivo")


def test_masks_are_valid():
    worm = build_worm(SyntheticConfig(seed=1))
    g = worm.graph
    assert not bool(torch.diagonal(g.a_chem).any())
    assert not bool(torch.diagonal(g.a_pep).any())
    assert torch.equal(g.a_gap, g.a_gap.T)


def test_peptidergic_contribution_non_negligible():
    """El canal peptidérgico debe pesar en los datos (si no, no es identificable)."""
    worm = build_worm(SyntheticConfig(seed=0))
    assert worm.meta["peptidergic_contribution"] > 0.02, worm.meta["peptidergic_contribution"]


def test_atlas_stimulates_every_neuron():
    cfg = SyntheticConfig(seed=0)
    worm = build_worm(cfg)
    n = cfg.n_neurons
    assert worm.atlas_u.shape == (n, cfg.n_steps, n)
    assert worm.atlas_v.shape == (n, cfg.n_steps, n)
    assert torch.equal(worm.stim_idx, torch.arange(n))


def test_true_weights_match_masks():
    """Los pesos verdaderos son nulos fuera del soporte de su máscara."""
    worm = build_worm(SyntheticConfig(seed=2))
    g = worm.graph
    assert torch.all(worm.w_chem_true[~g.a_chem] == 0)
    assert torch.all(worm.w_pep_true[~g.a_pep] == 0)
    assert torch.all(worm.w_gap_true[~g.a_gap] == 0)
