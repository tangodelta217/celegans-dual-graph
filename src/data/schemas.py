"""Esquemas y validadores de los artefactos de datos de la Fase 1 (contrato del pipeline).

Cada artefacto se construye con una función pura en `src/data/` y se valida aquí antes de
escribirse en `data/processed/`. Los esquemas siguen la especificación (Fase 1,
"Especificaciones (esquemas de los artefactos)"). El número de neuronas `N` lo fija el
`neuron_registry` (subconjunto de trabajo); aquí no se hardcodea.

Convención de índices (idéntica al modelo): `W[j, i]` = arista fuente j -> destino i.
El orden de filas/columnas de TODAS las matrices `[N, N]` es el `idx` del registro.
"""

from __future__ import annotations

import numpy as np

# Columnas obligatorias del registro de neuronas (neuron_registry.parquet).
REGISTRY_COLUMNS = [
    "canonical_name",   # nombre canónico (convención de referencia, p. ej. la del conectoma)
    "idx",              # 0..N-1, define el orden de filas/columnas de las matrices
    "in_connectome",    # bool
    "in_cengen",        # bool
    "in_atlas",         # bool
    "in_wormid",        # bool
    "neurotransmitter", # str (p. ej. 'GABA', 'ACh', 'Glu', ...) o ''/desconocido
    "class",            # str: clase neuronal
    "position_xyz",     # posición (x,y,z) o nulo
]

# Artefactos [N, N] y [N]: (nombre de archivo, dtype esperado, ¿simétrico?).
MATRIX_ARTIFACTS = {
    "A_chem": dict(dtype="float", symmetric=False),   # conteo de sinapsis, dirigido
    "A_gap": dict(dtype="float", symmetric=True),     # uniones gap, simétrico, >= 0
    "A_pep_mask": dict(dtype="bool", symmetric=False),  # arista peptidérgica permitida
}
VECTOR_ARTIFACTS = {
    "sign_prior": dict(dtype="int"),  # +1 excit. / -1 inhib. / 0 desconocido
}

# Claves de los .npz del atlas y del espontáneo (formas en función de N, K, T, R).
ATLAS_KEYS = {
    "stim_idx": "[K]",          # neurona estimulada por trial
    "resp_traces": "[K, T, N]", # respuesta de calcio (NaN donde no medido)
    "resp_sign": "[K, N]",      # +1/-1/0
    "resp_amplitude": "[K, N]",
    "resp_latency": "[K, N]",
}
SPONTANEOUS_KEYS = {
    "traces": "[R, T_r, N]",       # NaN donde no identificado
    "identified_mask": "[R, N]",   # qué neuronas están identificadas por grabación
}


def validate_matrix(name: str, arr: np.ndarray, n: int) -> None:
    """Valida forma/dtype/simetría de una matriz [N, N] de adyacencia/peso."""
    spec = MATRIX_ARTIFACTS[name]
    if arr.shape != (n, n):
        raise ValueError(f"{name}: forma {arr.shape}, se esperaba ({n}, {n})")
    if np.any(np.diag(arr)):
        raise ValueError(f"{name}: la diagonal debe ser nula (sin autoconexiones)")
    if spec["symmetric"] and not np.allclose(arr, arr.T):
        raise ValueError(f"{name}: debe ser simétrico")
    if name == "A_gap" and np.any(arr < 0):
        raise ValueError("A_gap: las conductancias gap deben ser >= 0")


def validate_sign_prior(arr: np.ndarray, n: int) -> None:
    if arr.shape != (n,):
        raise ValueError(f"sign_prior: forma {arr.shape}, se esperaba ({n},)")
    if not set(np.unique(arr)).issubset({-1, 0, 1}):
        raise ValueError("sign_prior: valores deben ser -1/0/+1")
