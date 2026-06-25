"""Construcción del `neuron_registry`: nodo raíz del pipeline (Fase 1).

Subconjunto = neuronas SOMÁTICAS de cabeza identificables por el atlas (decisiones del
director): se parte del `head_ids` del atlas (188, que incluye 20 faríngeas), se EXCLUYE la
faringe (semi-autónoma, acoplada vía RIP), y se mantiene AIAR (única sin medida del atlas)
como nodo oculto. Espacio de IDs canónico = atlas (`wormneuroatlas`, L/R separado).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.naming import (AWC_LR_TO_CANON, LR_ASYMMETRIC, canon_to_anat, norm_pad)


def cook_neuron_names(raw_dir: Path) -> set[str]:
    """Conjunto de nombres de neurona del conectoma de Cook (hoja química)."""
    ch = pd.read_excel(raw_dir / "connectome" / "Cook2019_SI5_corrected_July2020.xlsx",
                       sheet_name="hermaphrodite chemical", header=None)
    rows = ch.iloc[3:, 2].dropna().astype(str).str.strip()
    cols = ch.iloc[2, 3:].dropna().astype(str).str.strip()
    return {n for n in (set(rows) | set(cols)) if n and n.upper() == n and not n.startswith("PHARYNX")}


def ripoll_neuron_names(raw_dir: Path) -> set[str]:
    toks = (raw_dir / "peptidergic" / "ripoll2023_neuronID.txt").read_text().split()
    return {t for t in toks if any(c.isalpha() for c in t) and t not in ("nodeID", "nodeLabel")}


def build_registry(atlas, raw_dir: Path) -> pd.DataFrame:
    """Devuelve el `neuron_registry` (168 neuronas somáticas de cabeza), indexado por `idx`."""
    head_anat = sorted(set(str(x) for x in atlas.head_ids))            # 188 (incl. faringe)
    pharynx = set(str(x) for x in atlas.pharynx_ids)                   # 20
    somatic_anat = [h for h in head_anat if h not in pharynx]          # 168
    canonical = [AWC_LR_TO_CANON.get(h, h) for h in somatic_anat]      # convención AWC anat->funcional

    ai_all = list(atlas.ids_to_ai(np.array(canonical)))
    ok = [(a is not None and int(a) >= 0) for a in ai_all]
    if not all(ok):
        missing = [c for c, k in zip(canonical, ok) if not k]
        raise RuntimeError(f"neuronas somáticas sin mapear al atlas: {missing}")
    names = canonical
    ais = [int(a) for a in ai_all]

    occ = atlas.get_signal_propagation_occurrence_matrix()
    head_ai = np.array(ais)
    sub = np.ix_(head_ai, head_ai)
    measured_any = (occ[sub].sum(0) + occ[sub].sum(1)) > 0

    cook = {norm_pad(x) for x in cook_neuron_names(raw_dir)}
    ripoll = {norm_pad(x) for x in ripoll_neuron_names(raw_dir)}
    cengen_classes = list(atlas.cengen.get_neuron_ids())

    rows = []
    for k, (name, ai) in enumerate(zip(names, ais)):
        ci = int(atlas.cengen_is[ai]) if atlas.cengen_is[ai] >= 0 else -1
        anat = canon_to_anat(name)
        rows.append(dict(
            canonical_name=name, idx=k, ai=ai,
            anat_name=anat,
            cengen_class=cengen_classes[ci] if ci >= 0 else "",
            in_connectome=norm_pad(anat) in cook,
            in_cengen=ci >= 0,
            in_atlas=True,
            measured=bool(measured_any[k]),
            in_wormid=pd.NA,                 # pendiente: integración del espontáneo (NeuroPAL/WormID)
            lr_asymmetric=name in LR_ASYMMETRIC,
        ))
    df = pd.DataFrame(rows)
    df["idx"] = df.index
    return df
