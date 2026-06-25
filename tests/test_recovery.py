"""Puerta del gusano sintético (Fase 0): recuperación de pesos conocidos.

Criterio de la especificación: con 20 neuronas y datos sintéticos sin ruido, la
correlación entre pesos recuperados y verdaderos > 0.95.

Criterios por niveles (decisión de la sesión):
  - Nivel A ('voltage'): recuperar desde el estado latente v, SIN observación de calcio.
    Exige corr > 0.95 en W_chem, W_gap y W_pep (aísla la maquinaria de gradiente).
  - Nivel B ('calcium'): recuperar a través del modelo de observación de calcio (realista).
    Exige corr > 0.95 en W_chem y W_gap; W_pep con umbral más laxo (> 0.80) y caracterizado.

Estos tests son la "puerta" de la Fase 0: si están en rojo en datos limpios, el
problema es el código, no la biología. NO se debe avanzar a Fase 1 con ellos en rojo.
"""

import pytest

from src.synth.generator import SyntheticConfig, build_worm
from src.synth.recovery import recover_weights

# Config del test: 20 neuronas (requisito de la spec), trial corto para velocidad.
_CFG = SyntheticConfig(seed=0, n_neurons=20, n_steps=60, noise_std=0.0)
_OPT_STEPS = 1500
_LR = 5e-2


@pytest.fixture(scope="module")
def worm():
    return build_worm(_CFG)


def test_synthetic_regime_is_identifiable(worm):
    """Pre-condición: el régimen generado es estable y el canal peptidérgico pesa."""
    assert worm.meta["finite"]
    assert worm.meta["spectral_radius_fast"] < 1.0
    assert worm.meta["peptidergic_contribution"] > 0.05


def test_recovery_level_a_voltage(worm):
    """Nivel A: recuperación desde v (sin calcio). corr > 0.95 en los tres pesos."""
    res = recover_weights(worm, observe="voltage", n_steps=_OPT_STEPS, lr=_LR, seed=0)
    assert res.corr_chem > 0.95, f"W_chem corr={res.corr_chem:.4f}"
    assert res.corr_gap > 0.95, f"W_gap corr={res.corr_gap:.4f}"
    assert res.corr_pep > 0.95, f"W_pep corr={res.corr_pep:.4f}"


def test_recovery_level_b_calcium(worm):
    """Nivel B: recuperación vía calcio (realista). chem/gap > 0.95, pep > 0.80."""
    res = recover_weights(worm, observe="calcium", n_steps=_OPT_STEPS, lr=_LR, seed=0)
    assert res.corr_chem > 0.95, f"W_chem corr={res.corr_chem:.4f}"
    assert res.corr_gap > 0.95, f"W_gap corr={res.corr_gap:.4f}"
    # Umbral laxo para W_pep a través del calcio; si baja de 0.80, es un hallazgo de
    # identificabilidad que afecta a la Fase 3 (parar y reportar).
    assert res.corr_pep > 0.80, f"W_pep corr={res.corr_pep:.4f} (posible problema de identificabilidad)"
