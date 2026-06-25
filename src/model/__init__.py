"""Módulos del modelo: grafo del conectoma, dinámica dual y observación de calcio."""

from src.model.graph import ConnectomeGraph
from src.model.dynamics import CalciumObservation, DualGraphDynamics

__all__ = ["ConnectomeGraph", "DualGraphDynamics", "CalciumObservation"]
