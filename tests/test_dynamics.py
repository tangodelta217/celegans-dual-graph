"""Tests del núcleo de dinámica: formas, estabilidad y convención de índices.

La convención de índices (W[j,i] = arista fuente j -> destino i) es crítica para toda
la correctitud del proyecto; aquí se verifica con casos de una sola arista.
"""

import torch

from src.model.dynamics import DualGraphDynamics
from src.model.graph import ConnectomeGraph


def _single_chem_edge(n=4, src=0, dst=1):
    a_chem = torch.zeros(n, n, dtype=torch.bool)
    a_chem[src, dst] = True
    a_gap = torch.zeros(n, n, dtype=torch.bool)
    a_pep = torch.zeros(n, n, dtype=torch.bool)
    sp = torch.zeros(n, dtype=torch.long)
    return ConnectomeGraph(a_chem, a_gap, a_pep, sp)


def test_forward_shapes_and_finite():
    g = _single_chem_edge()
    m = DualGraphDynamics(g, use_peptidergic=True, use_gap=True)
    u = torch.zeros(3, 10, g.n)
    out = m(u)
    for key in ("v", "s", "r", "c"):
        assert out[key].shape == (3, 10, g.n)
        assert torch.isfinite(out[key]).all()


def test_chem_edge_directionality():
    """Una arista 0->1: estimular 0 debe mover 1; estimular 1 NO debe mover 0."""
    g = _single_chem_edge(src=0, dst=1)
    m = DualGraphDynamics(g, use_peptidergic=False, use_gap=False)
    with torch.no_grad():
        m.raw_chem[0, 1] = 1.0  # peso positivo en la arista 0->1

    # Estímulo en la neurona 0.
    u0 = torch.zeros(1, 30, g.n)
    u0[0, :, 0] = 1.0
    v_stim0 = m(u0)["v"][0, -1]
    assert v_stim0[1].abs() > 1e-3, "el destino 1 debería responder al estimular la fuente 0"

    # Estímulo en la neurona 1: la 0 no recibe arista entrante => no debe moverse.
    u1 = torch.zeros(1, 30, g.n)
    u1[0, :, 1] = 1.0
    v_stim1 = m(u1)["v"][0, -1]
    assert v_stim1[0].abs() < 1e-6, "la fuente 0 no debe responder al estimular el destino 1"


def test_gap_is_symmetric_coupling():
    """Una unión gap {0,1}: estimular 0 mueve 1 y estimular 1 mueve 0 (acoplamiento bidireccional)."""
    n = 3
    a_chem = torch.zeros(n, n, dtype=torch.bool)
    a_gap = torch.zeros(n, n, dtype=torch.bool)
    a_gap[0, 1] = a_gap[1, 0] = True
    a_pep = torch.zeros(n, n, dtype=torch.bool)
    sp = torch.zeros(n, dtype=torch.long)
    g = ConnectomeGraph(a_chem, a_gap, a_pep, sp)
    m = DualGraphDynamics(g, use_peptidergic=False, use_gap=True)
    with torch.no_grad():
        m.raw_gap[0, 1] = m.raw_gap[1, 0] = 0.5

    u0 = torch.zeros(1, 30, n)
    u0[0, :, 0] = 1.0
    assert m(u0)["v"][0, -1, 1].abs() > 1e-3
    u1 = torch.zeros(1, 30, n)
    u1[0, :, 1] = 1.0
    assert m(u1)["v"][0, -1, 0].abs() > 1e-3


def test_peptidergic_toggle_changes_output():
    """Con W_pep no nula, activar/desactivar el canal peptidérgico cambia la salida."""
    n = 4
    a_chem = torch.zeros(n, n, dtype=torch.bool)
    a_chem[0, 1] = True
    a_gap = torch.zeros(n, n, dtype=torch.bool)
    a_pep = torch.zeros(n, n, dtype=torch.bool)
    a_pep[0, 2] = True
    sp = torch.zeros(n, dtype=torch.long)
    g = ConnectomeGraph(a_chem, a_gap, a_pep, sp)
    m = DualGraphDynamics(g, use_peptidergic=True, use_gap=False)
    with torch.no_grad():
        m.raw_chem[0, 1] = 0.8
        m.raw_pep[0, 2] = 0.8
    u = torch.zeros(1, 40, n)
    u[0, 2:22, 0] = 1.0
    v_full = m(u)["v"]
    m.use_peptidergic = False
    v_anat = m(u)["v"]
    # La neurona 2 solo recibe por el canal peptidérgico: debe diferir.
    assert (v_full[0, -1, 2] - v_anat[0, -1, 2]).abs() > 1e-3
