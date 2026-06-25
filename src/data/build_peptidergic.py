"""Construcción de A_pep_mask (Ripoll-Sánchez 2023), 3 modelos de alcance, por el registro.

La red de Ripoll es DIRIGIDA: fila = neurona EMISORA (expresa el neuropéptido NPP),
columna = RECEPTORA (expresa el GPCR). Valor = nº de pares NPP-GPCR co-expresados que
conectan emisor -> receptor. Convención del proyecto W[fuente, destino] = [emisor, receptor],
por lo que A_pep_mask[i, j] = (peso emisor_i -> receptor_j > 0). La orientación se verifica
en el runner contra `wormneuroatlas.PeptideGPCR` (carga independiente de los mismos datos).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.naming import canon_to_anat, norm_pad

MODELS = ("short", "mid", "long")


def _load_ripoll(raw_dir: Path, model: str) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "peptidergic" / f"ripoll2023_{model}_range.csv", index_col=0)
    df.index = [norm_pad(str(r)) for r in df.index]
    df.columns = [norm_pad(str(c)) for c in df.columns]
    return df


def _registry_ripoll_labels(registry: pd.DataFrame) -> list[str]:
    return [norm_pad(canon_to_anat(n)) for n in registry["canonical_name"]]


def build_a_pep_weight(raw_dir: Path, registry: pd.DataFrame, model: str) -> np.ndarray:
    """Matriz de pesos peptidérgicos (nº de pares NPP-GPCR) emisor->receptor, por el registro."""
    df = _load_ripoll(raw_dir, model)
    labels = _registry_ripoll_labels(registry)
    sub = df.reindex(index=labels, columns=labels).fillna(0.0).to_numpy(dtype=float)
    np.fill_diagonal(sub, 0.0)
    return sub


def build_a_pep_masks(raw_dir: Path, registry: pd.DataFrame) -> dict[str, np.ndarray]:
    """Devuelve {modelo: A_pep_mask [N,N] bool} para short/mid/long (mid = titular)."""
    return {m: build_a_pep_weight(raw_dir, registry, m) > 0 for m in MODELS}
