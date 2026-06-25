"""Tests de ConnectomeGraph: validación de las invariantes estructurales."""

import pytest
import torch

from src.model.graph import ConnectomeGraph


def _valid_masks(n=5):
    a_chem = torch.zeros(n, n, dtype=torch.bool)
    a_chem[0, 1] = True
    a_chem[2, 3] = True
    a_gap = torch.zeros(n, n, dtype=torch.bool)
    a_gap[1, 2] = a_gap[2, 1] = True
    a_pep = torch.zeros(n, n, dtype=torch.bool)
    a_pep[0, 4] = True
    sign_prior = torch.zeros(n, dtype=torch.long)
    return a_chem, a_gap, a_pep, sign_prior


def test_valid_graph_builds():
    g = ConnectomeGraph(*_valid_masks())
    assert g.n == 5


def test_rejects_diagonal():
    a_chem, a_gap, a_pep, sp = _valid_masks()
    a_chem[2, 2] = True
    with pytest.raises(ValueError, match="autoconexiones"):
        ConnectomeGraph(a_chem, a_gap, a_pep, sp)


def test_rejects_asymmetric_gap():
    a_chem, a_gap, a_pep, sp = _valid_masks()
    a_gap[3, 4] = True  # rompe la simetría (no se añade [4,3])
    with pytest.raises(ValueError, match="simétrica"):
        ConnectomeGraph(a_chem, a_gap, a_pep, sp)


def test_rejects_non_bool():
    a_chem, a_gap, a_pep, sp = _valid_masks()
    with pytest.raises(TypeError, match="bool"):
        ConnectomeGraph(a_chem.float(), a_gap, a_pep, sp)
