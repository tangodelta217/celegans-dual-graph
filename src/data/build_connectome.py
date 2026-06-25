"""Construcción de A_chem, A_gap (Cook 2019) y sign_prior (CeNGEN), indexados por el registro.

Convención: W[fuente, destino]. La hoja "hermaphrodite chemical" de Cook es DIRIGIDA con
filas = neurona PRESINÁPTICA (emisora) y columnas = POSTSINÁPTICA (receptora), de modo que
A_chem[i, j] = nº de sinapsis i -> j (se verifica la orientación contra el conectoma del atlas).
La hoja "gap jn symmetric" es simétrica (A_gap = A_gap^T, >= 0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.naming import canon_to_anat, norm_pad

_GABA = ("unc-25", "unc-47")
_ACH = ("unc-17", "cha-1")
_GLU = ("eat-4",)


def _read_cook_sheet(raw_dir: Path, sheet: str) -> pd.DataFrame:
    """Lee una hoja de Cook como matriz [row_neuron x col_neuron] con etiquetas normalizadas."""
    ch = pd.read_excel(raw_dir / "connectome" / "Cook2019_SI5_corrected_July2020.xlsx",
                       sheet_name=sheet, header=None)
    row_lbl = ch.iloc[3:, 2].astype(str).str.strip().tolist()
    col_lbl = ch.iloc[2, 3:].astype(str).str.strip().tolist()
    body = ch.iloc[3:, 3:].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
    df = pd.DataFrame(body, index=row_lbl, columns=col_lbl)
    df = df.loc[[r for r in df.index if r and r != "nan"], [c for c in df.columns if c and c != "nan"]]
    df.index = [norm_pad(r) for r in df.index]
    df.columns = [norm_pad(c) for c in df.columns]
    # colapsar posibles duplicados por normalización (sum)
    df = df.groupby(level=0).sum().T.groupby(level=0).sum().T
    return df


def _registry_cook_labels(registry: pd.DataFrame) -> list[str]:
    return [norm_pad(canon_to_anat(n)) for n in registry["canonical_name"]]


def build_a_chem(raw_dir: Path, registry: pd.DataFrame) -> np.ndarray:
    """A_chem [N, N] (conteo de sinapsis químicas, dirigido i->j)."""
    df = _read_cook_sheet(raw_dir, "hermaphrodite chemical")
    labels = _registry_cook_labels(registry)
    sub = df.reindex(index=labels, columns=labels).fillna(0.0).to_numpy(dtype=float)
    np.fill_diagonal(sub, 0.0)
    return sub


def build_a_gap(raw_dir: Path, registry: pd.DataFrame) -> np.ndarray:
    """A_gap [N, N] (uniones gap, simétrico, >= 0)."""
    df = _read_cook_sheet(raw_dir, "hermaphrodite gap jn symmetric")
    labels = _registry_cook_labels(registry)
    sub = df.reindex(index=labels, columns=labels).fillna(0.0).to_numpy(dtype=float)
    sub = 0.5 * (sub + sub.T)   # forzar simetría exacta (la fuente ya es simétrica)
    np.fill_diagonal(sub, 0.0)
    return sub


def build_sign_prior(raw_dir: Path, registry: pd.DataFrame, threshold: int = 2) -> tuple[np.ndarray, dict]:
    """sign_prior [N] (+1 excit. / -1 inhib. / 0 neutro) por neurotransmisor (CeNGEN).

    Regla (prior SUAVE, no verdad): GABA (unc-25/unc-47) -> -1; ACh (unc-17/cha-1) -> +1;
    **glutamato (eat-4) -> 0 (NEUTRO)**. Motivo: eat-4+ indica que la neurona LIBERA glutamato,
    no su signo — el glutamato puede ser excitatorio o inhibitorio según el receptor
    postsináptico (canales de cloruro activados por glutamato = inhibitorio). El signo real es
    a nivel de arista/postsináptico; aquí solo se ancla ACh/GABA y se deja que el modelo aprenda
    el resto. Es regularización suave que el modelo sobrescribe. Devuelve también un desglose.
    """
    cg = pd.read_csv(raw_dir / "cengen" / f"cengen_021821_threshold{threshold}.csv")
    cg = cg.set_index("gene_name")
    classes = set(c for c in cg.columns if c != "Wormbase_ID")

    def expressed(genes, cls):
        return any(g in cg.index and cls in classes and float(cg.loc[g, cls]) > 0 for g in genes)

    n = len(registry)
    sp = np.zeros(n, dtype=int)
    breakdown = {"GABA(-1)": 0, "ACh(+1)": 0, "Glu(0_neutro)": 0, "desconocido(0)": 0, "clase_ausente": 0}
    for k, cls in enumerate(registry["cengen_class"]):
        if cls not in classes:
            breakdown["clase_ausente"] += 1
            continue
        if expressed(_GABA, cls):
            sp[k] = -1; breakdown["GABA(-1)"] += 1
        elif expressed(_ACH, cls):
            sp[k] = 1; breakdown["ACh(+1)"] += 1
        elif expressed(_GLU, cls):
            breakdown["Glu(0_neutro)"] += 1   # neutro: el signo del glutamato es postsináptico
        else:
            breakdown["desconocido(0)"] += 1
    return sp, breakdown
