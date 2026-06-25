"""Reglas de armonización de nombres entre fuentes (auditable; Fase 1).

TABLA DE SINÓNIMOS — todas las reglas para mapear el nombre canónico (atlas,
`wormneuroatlas`, L/R separado) a cada fuente. El 100% de cobertura (168/168 en Cook,
Ripoll y CeNGEN) indica que esta tabla es completa para el subconjunto.

Reglas:
  1. AWC (estocástica): identidad MOLECULAR ON/OFF (CeNGEN) es la que dirige aristas
     peptidérgicas y prior de signo. El cableado anatómico de Cook (L/R) es ~simétrico
     para AWC, así que asignar L/R a los nodos ON/OFF es de bajo riesgo y sigue la
     convención del atlas.  canónico AWCON/AWCOFF  <->  Cook/Ripoll AWCL/AWCR  <->  CeNGEN AWC_ON/AWC_OFF.
  2. Padding de ceros en neuronas numeradas:  atlas DA1/VB1/AS1  <->  Cook/Ripoll DA01/VB01/AS01.
  3. CeNGEN clase->neurona: vía `atlas.cengen_is` (cada neurona individual -> su clase),
     que ya resuelve cuádruples (IL1/IL2 DV, OLQ DV, RMD DV, SMD DV, URY DV, CEP DV, etc.):
     cada miembro individual hereda el perfil de su clase, con las clases L/R-distintas
     (ASE, AWC) tratadas aparte (ver `LR_ASYMMETRIC`).

Convención de índices del proyecto: W[fuente, destino].
"""

from __future__ import annotations

import re

# --- AWC (convención; AWC es estocástica) ---
AWC_LR_TO_CANON = {"AWCL": "AWCOFF", "AWCR": "AWCON"}   # anatómico (head_ids/Cook/Ripoll) -> canónico
AWC_CANON_TO_LR = {"AWCOFF": "AWCL", "AWCON": "AWCR"}   # canónico -> anatómico (Cook/Ripoll)
AWC_CANON_TO_CENGEN = {"AWCOFF": "AWC_OFF", "AWCON": "AWC_ON"}

# --- clases con perfil L/R DISTINTO (no se simetrizan) ---
ASE_DETERMINISTIC = {"ASEL", "ASER"}   # lateralización determinista
AWC_STOCHASTIC = {"AWCON", "AWCOFF"}   # asimetría estocástica (mapeo L/R = convención)
LR_ASYMMETRIC = ASE_DETERMINISTIC | AWC_STOCHASTIC


def norm_pad(name: str) -> str:
    """Normaliza padding de ceros: 'DA01' -> 'DA1', 'DA1' -> 'DA1'. Otros nombres intactos."""
    m = re.fullmatch(r"([A-Z]+)0*(\d+)", name)
    return f"{m.group(1)}{int(m.group(2))}" if m else name


def canon_to_anat(name: str) -> str:
    """Nombre canónico (atlas) -> nombre anatómico de Cook/Ripoll (AWC; padding NO, ver norm_pad)."""
    return AWC_CANON_TO_LR.get(name, name)


def load_atlas(merge_bilateral: bool = False, verbose: bool = False):
    """Carga `wormneuroatlas.NeuroAtlas` con WormBase stubeado.

    El componente WormBase hace una llamada HTTP en vivo (devuelve JSON inválido) y solo
    aporta info de genes, innecesaria aquí; se sustituye por un stub para trabajar offline.
    """
    import wormneuroatlas as wa

    class _DummyWormBase:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, n):
            return lambda *a, **k: None

    wa.WormBase = _DummyWormBase
    return wa.NeuroAtlas(merge_bilateral=merge_bilateral, verbose=verbose)
