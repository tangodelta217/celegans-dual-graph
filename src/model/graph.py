"""Contenedor inmutable de la estructura del grafo (máscaras de adyacencia y prior de signo).

Convención de índices (fijada para todo el proyecto):

    W[j, i]  es el peso de la arista  fuente j -> destino i   (índice [source, target]).

La entrada sináptica a la neurona destino ``i`` es  ``sum_j W[j, i] * phi(v_j)``,
que en forma matricial es ``phi(v) @ W`` (ver especificacion_tfm_celegans.md, I.2-I.3).

Las máscaras ``A_chem``, ``A_gap``, ``A_pep`` son **fijas** (no se aprenden); solo
los pesos ``W_*`` enmascarados por ellas son parámetros del modelo.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ConnectomeGraph:
    """Estructura fija del grafo dual: máscaras y prior de signo.

    Atributos
    ---------
    a_chem : Tensor [N, N] bool
        Máscara de sinapsis químicas, dirigida (``a_chem[j, i]`` = existe j -> i).
    a_gap : Tensor [N, N] bool
        Máscara de uniones gap, **simétrica**.
    a_pep : Tensor [N, N] bool
        Máscara de aristas peptidérgicas candidatas (co-expresión NP-receptor).
    sign_prior : Tensor [N] int
        Signo del neurotransmisor de la neurona *fuente* (+1 excit. / -1 inhib. / 0 desconocido).
        En Fase 0 puede ser todo 0 (no se usa el prior en la prueba de recuperación).
    """

    a_chem: Tensor
    a_gap: Tensor
    a_pep: Tensor
    sign_prior: Tensor

    def __post_init__(self) -> None:
        n = self.a_chem.shape[0]
        for name, mask in (("a_chem", self.a_chem), ("a_gap", self.a_gap), ("a_pep", self.a_pep)):
            if mask.shape != (n, n):
                raise ValueError(f"{name} debe ser [N, N]; recibido {tuple(mask.shape)}")
            if mask.dtype != torch.bool:
                raise TypeError(f"{name} debe ser dtype=torch.bool; recibido {mask.dtype}")
            if bool(torch.diagonal(mask).any()):
                raise ValueError(f"{name} no debe tener autoconexiones (diagonal no nula)")
        if not torch.equal(self.a_gap, self.a_gap.T):
            raise ValueError("a_gap debe ser simétrica (uniones gap no dirigidas)")
        if self.sign_prior.shape != (n,):
            raise ValueError(f"sign_prior debe ser [N]; recibido {tuple(self.sign_prior.shape)}")

    @property
    def n(self) -> int:
        """Número de neuronas."""
        return self.a_chem.shape[0]

    def to(self, device: torch.device | str) -> "ConnectomeGraph":
        """Devuelve una copia con todos los tensores en ``device``."""
        return ConnectomeGraph(
            a_chem=self.a_chem.to(device),
            a_gap=self.a_gap.to(device),
            a_pep=self.a_pep.to(device),
            sign_prior=self.sign_prior.to(device),
        )
