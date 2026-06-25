"""Puerta de la MVP (Fase 2): recuperación por ESTADÍSTICO PROCESADO + pérdida ponderada.

Valida la formulación EXACTA del modelo real: estimular cada neurona -> estadístico de respuesta
por par (amplitud con signo vía transformada de calcio) -> pérdida ponderada (4-cat + doble
rebalanceo) -> **predecir pares held-out**. La métrica es la predicción held-out (signo+amplitud),
NO la recuperación de pesos (subdeterminada bajo la escasez realista del atlas; ver
recovery_statistic.StatGateResult). El objetivo sintético reproduce el doble desbalance
(~mayoría de ceros + sesgo excit:inhib) para validar que la pérdida ponderada lo maneja.
"""

import torch

from src.synth.generator import SyntheticConfig, build_worm
from src.synth.recovery_statistic import make_statistic_target, recover_and_predict
from src.train.loss import effective_weights

_CFG = SyntheticConfig(seed=0, n_neurons=40, n_steps=60, pep_scale=0.0, chem_bias=0.5,
                       density_chem=0.12, density_gap=0.06)


def test_weighted_loss_balances_classes():
    """Las tres clases {excit, inhib, cero} reciben el mismo peso total (corrige el doble desbalance)."""
    cat = torch.tensor([[0, 1, 1, 2], [1, 0, 3, 2], [1, 1, 0, 1], [2, 2, 3, 0]])
    amp = torch.tensor([[0., 2., 3., 0.], [-1., 0., 0., 0.], [4., 5., 0., -2.], [0., 0., 0., 0.]])
    w = effective_weights(cat, amp)
    a = cat == 1
    excit = a & (amp > 0); inhib = a & (amp < 0); zero = (cat == 2) | (cat == 3)
    assert torch.isclose(w[excit].sum(), torch.tensor(1.0, dtype=w.dtype))
    assert torch.isclose(w[inhib].sum(), torch.tensor(1.0, dtype=w.dtype))
    assert torch.isclose(w[zero].sum(), torch.tensor(1.0, dtype=w.dtype))
    assert float(w[cat == 0].sum()) == 0.0   # c excluido


def test_mvp_gate_heldout_prediction():
    """Métrica real de la MVP: predicción de pares held-out (signo + amplitud) generaliza."""
    worm = build_worm(_CFG)
    tgt = make_statistic_target(worm, c_frac=0.30, sig_quantile=0.95, seed=0)
    # desbalance realista presente (mayoría ceros + sesgo excitatorio)
    assert tgt["imbalance"]["frac_zero"] > 0.85
    assert tgt["imbalance"]["a_excit"] > tgt["imbalance"]["a_inhib"]
    res = recover_and_predict(worm, tgt, test_frac=0.20, n_steps=3000, lr=5e-2, seed=0)
    assert res.heldout_amp_corr > 0.85, f"amplitud corr held-out={res.heldout_amp_corr:.3f}"
    assert res.heldout_sign_acc > 0.9, f"signo acc held-out={res.heldout_sign_acc:.3f}"
