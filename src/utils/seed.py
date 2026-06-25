"""Fijación de semillas para reproducibilidad (requisito innegociable del TFM)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fija la semilla de Python, NumPy y PyTorch.

    Con ``deterministic=True`` también fuerza algoritmos deterministas de cuDNN/CUDA
    cuando aplica. Toda cifra de la memoria debe ser reproducible desde una semilla.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Determinismo bit-exacto en CUDA (no solo cuDNN): el entrenamiento del modelo de tasa en
        # GPU NO era bit-reproducible run-to-run sin esto (auditoría Fase 5). CUBLAS_WORKSPACE_CONFIG
        # debe estar en el entorno ANTES de inicializar CUDA (se fija también en los lanzadores).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
