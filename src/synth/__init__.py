"""Generador del "gusano sintético" y prueba de recuperación de pesos (Fase 0)."""

from src.synth.generator import SyntheticConfig, SyntheticWorm
from src.synth.recovery import RecoveryResult, recover_weights

__all__ = ["SyntheticConfig", "SyntheticWorm", "RecoveryResult", "recover_weights"]
