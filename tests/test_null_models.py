"""Invariantes de los modelos nulos de A_pep (control de especificidad, Fase 3).

El titular usa `directed_degree_preserving` (nulo CONGELADO). El diagnóstico de
identificabilidad usa `directed_erdos_renyi` (nulo más débil). Estos tests fijan que cada
nulo hace EXACTAMENTE lo que su nombre promete, porque toda la interpretación del veredicto
de Fase 3 descansa en esa distinción.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval.null_models import (
    check_degrees_preserved,
    degrade_mask,
    directed_degree_preserving,
    directed_erdos_renyi,
)


def _sample_mask(n=60, density=0.04, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)) < density
    np.fill_diagonal(A, False)
    return A


def test_erdos_renyi_preserves_edge_count():
    A = _sample_mask()
    er = directed_erdos_renyi(A, seed=1000)
    assert int(er.sum()) == int(A.sum())


def test_erdos_renyi_no_self_loops():
    A = _sample_mask()
    er = directed_erdos_renyi(A, seed=1000)
    assert int(np.diag(er).sum()) == 0


def test_erdos_renyi_does_not_preserve_degree():
    # Con grados de partida heterogéneos, el ER NO debe conservar in/out-degree por nodo.
    A = _sample_mask()
    er = directed_erdos_renyi(A, seed=1000)
    assert not check_degrees_preserved(A, er)


def test_erdos_renyi_deterministic_and_seed_varies():
    A = _sample_mask()
    assert np.array_equal(directed_erdos_renyi(A, seed=7), directed_erdos_renyi(A, seed=7))
    assert not np.array_equal(directed_erdos_renyi(A, seed=7), directed_erdos_renyi(A, seed=8))


def test_erdos_renyi_empty_mask():
    A = np.zeros((10, 10), dtype=bool)
    er = directed_erdos_renyi(A, seed=1)
    assert int(er.sum()) == 0


def test_degree_preserving_preserves_degree():
    A = _sample_mask()
    dp = directed_degree_preserving(A, seed=1000)
    assert check_degrees_preserved(A, dp)
    assert int(dp.sum()) == int(A.sum())


def test_nulls_differ_from_each_other():
    # Los dos nulos deben producir grafos distintos (destruyen cosas distintas).
    A = _sample_mask()
    dp = directed_degree_preserving(A, seed=1000)
    er = directed_erdos_renyi(A, seed=1000)
    assert not np.array_equal(dp, er)


# ---- degrade_mask (curva de fidelidad del triage A) ----
def test_degrade_fidelity_endpoints():
    A = _sample_mask()
    assert np.array_equal(degrade_mask(A, 1.0, seed=1), A)          # f=1 -> real exacta
    assert check_degrees_preserved(A, degrade_mask(A, 0.0, seed=1))  # f=0 -> nulo de grado exacto


def test_degrade_preserves_edge_count():
    A = _sample_mask()
    E = int(A.sum())
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert int(degrade_mask(A, f, seed=3).sum()) == E           # capacidad constante


def test_degrade_no_self_loops():
    A = _sample_mask()
    for f in (0.0, 0.5, 0.9):
        assert int(np.diag(degrade_mask(A, f, seed=5)).sum()) == 0


def test_degrade_monotone_overlap_with_real():
    # A más fidelidad, más solape con la máscara real (en expectativa).
    A = _sample_mask()
    ov = [int((degrade_mask(A, f, seed=7) & A).sum()) for f in (0.0, 0.5, 1.0)]
    assert ov[0] <= ov[1] <= ov[2]
