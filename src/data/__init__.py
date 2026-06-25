"""Pipeline de datos (Fase 1): construcción determinista de los artefactos de la spec.

DAG con `neuron_registry` como raíz; cada paso es una función pura que lee artefactos
versionados (DVC) y escribe otro. Esquemas y validadores en `schemas.py`.
"""

from src.data import build_calcium, build_connectome, build_peptidergic, build_registry, schemas

__all__ = ["schemas", "build_registry", "build_connectome", "build_peptidergic", "build_calcium"]
