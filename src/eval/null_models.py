"""Modelos nulos para el control de especificidad: aleatorización de A_pep preservando grado DIRIGIDO.

El control negativo del titular (decisión del director) mantiene la CAPACIDAD constante
(mismo nº de aristas, mismos in/out-degree por nodo) pero destruye la ESTRUCTURA biológica.
Así, dual(A_pep real) vs dual(A_pep aleatoria) aísla la contribución de la estructura de
Ripoll-Sánchez del mero "más parámetros". Se usa un ENSEMBLE de aleatorizaciones.
"""

from __future__ import annotations

import numpy as np


def directed_degree_preserving(mask: np.ndarray, seed: int, swaps_per_edge: int = 15) -> np.ndarray:
    """Aleatoriza una máscara dirigida [N,N] bool preservando in-degree y out-degree por nodo.

    Double-edge swap dirigido: (a→b, c→d) -> (a→d, c→b). Conserva el out-degree de a,c y el
    in-degree de b,d. Evita autoconexiones y aristas duplicadas.
    """
    A = np.asarray(mask, dtype=bool)
    n = A.shape[0]
    edges = [tuple(e) for e in np.argwhere(A)]
    E = len(edges)
    if E < 2:
        return A.copy()
    edge_set = set(edges)
    rng = np.random.default_rng(seed)
    target, done, attempts, max_att = swaps_per_edge * E, 0, 0, swaps_per_edge * E * 30
    while done < target and attempts < max_att:
        attempts += 1
        i1, i2 = int(rng.integers(E)), int(rng.integers(E))
        if i1 == i2:
            continue
        a, b = edges[i1]
        c, d = edges[i2]
        if len({a, b, c, d}) < 4:          # evita solapes que crearían autoconexiones
            continue
        if (a, d) in edge_set or (c, b) in edge_set:
            continue
        edge_set.discard((a, b)); edge_set.discard((c, d))
        edge_set.add((a, d)); edge_set.add((c, b))
        edges[i1] = (a, d); edges[i2] = (c, b)
        done += 1
    out = np.zeros((n, n), dtype=bool)
    for (i, j) in edge_set:
        out[i, j] = True
    return out


def directed_erdos_renyi(mask: np.ndarray, seed: int) -> np.ndarray:
    """Nulo Erdős–Rényi dirigido: MISMO nº de aristas (misma densidad) que `mask`, pero el grado
    por nodo NO se preserva. Destruye estructura Y secuencia de grado; solo conserva la capacidad
    total (densidad). Sin autoconexiones ni duplicados (muestreo sin reemplazo de las posiciones
    off-diagonal).

    Es un nulo MÁS DÉBIL que `directed_degree_preserving`: el diagnóstico de identificabilidad
    (Fase 3) lo usa como desempate. Si el test real-vs-ER SÍ detecta señal cuando la estructura
    pesa (pep alto) pero real-vs-grado NO, entonces la no-detección contra grado es SUSTANTIVA
    (el grado ya explica todo lo identificable vía amplitud), no falta de potencia del arnés. Si
    ni siquiera detecta contra ER, el arnés está mal especificado.
    """
    A = np.asarray(mask, dtype=bool)
    n = A.shape[0]
    E = int(A.sum())
    out = np.zeros((n, n), dtype=bool)
    if E == 0:
        return out
    rng = np.random.default_rng(seed)
    off = np.argwhere(~np.eye(n, dtype=bool))     # posiciones off-diagonal (i!=j)
    idx = rng.choice(len(off), size=E, replace=False)
    for k in idx:
        i, j = off[k]
        out[i, j] = True
    return out


def check_degrees_preserved(mask: np.ndarray, randomized: np.ndarray) -> bool:
    """Verifica que in-degree y out-degree por nodo se conservan."""
    m, r = np.asarray(mask), np.asarray(randomized)
    return (np.array_equal(m.sum(1), r.sum(1)) and np.array_equal(m.sum(0), r.sum(0)))


def degrade_mask(mask: np.ndarray, fidelity: float, seed: int) -> np.ndarray:
    """Degrada una máscara dirigida conservando la CAPACIDAD (nº de aristas) constante.

    A `fidelity` se conservan `round(fidelity·E)` aristas verdaderas (subconjunto aleatorio) y el
    resto se rellena con aristas de una aleatorización de grado, de modo que el total = E siempre
    (capacidad constante). Extremos rigurosos:
      - `fidelity >= 1.0` ⇒ la máscara real exacta.
      - `fidelity <= 0.0` ⇒ `directed_degree_preserving` exacto (nulo de grado).
    Los puntos intermedios (curva de fidelidad) son CONFIRMATORIOS, no puerta de decisión.
    """
    A = np.asarray(mask, dtype=bool)
    n = A.shape[0]
    if fidelity >= 1.0:
        return A.copy()
    null = directed_degree_preserving(A, seed=seed)
    if fidelity <= 0.0:
        return null
    rng = np.random.default_rng(seed)
    true_edges = [tuple(e) for e in np.argwhere(A)]
    E = len(true_edges)
    n_keep = int(round(fidelity * E))
    keep_idx = rng.choice(E, size=n_keep, replace=False) if n_keep > 0 else np.array([], dtype=int)
    keep = {true_edges[i] for i in keep_idx}
    out = np.zeros((n, n), dtype=bool)
    for (i, j) in keep:
        out[i, j] = True
    need = E - n_keep
    # rellena desde el nulo de grado (aristas no ya conservadas), luego off-diagonal libre
    pool = [tuple(e) for e in np.argwhere(null) if tuple(e) not in keep]
    rng.shuffle(pool)
    for (i, j) in pool:
        if need <= 0:
            break
        if not out[i, j]:
            out[i, j] = True
            need -= 1
    if need > 0:   # caso raro de solape: completar con off-diagonal aleatorio
        off = [tuple(e) for e in np.argwhere(~np.eye(n, dtype=bool))]
        rng.shuffle(off)
        for (i, j) in off:
            if need <= 0:
                break
            if not out[i, j]:
                out[i, j] = True
                need -= 1
    return out


def sparsify_by_weight(weight: np.ndarray, density: float) -> np.ndarray:
    """Máscara DISPERSA: conserva las aristas de mayor peso hasta `density` (frac. de N²-N off-diag).

    La `A_pep` mid es muy densa (~conecta >50% de pares) → su aleatorización preserva-grado se
    parece demasiado a la real (test real-vs-random degenerado). Quedarse con los enlaces
    peptidérgicos MÁS FUERTES (mayor nº de pares NPP-GPCR) da una estructura específica y dispersa
    que SÍ se puede barajar de forma significativa.
    """
    w = np.asarray(weight, dtype=float).copy()
    n = w.shape[0]
    np.fill_diagonal(w, 0.0)
    n_off = n * (n - 1)
    k = max(1, int(round(density * n_off)))
    vals = w[w > 0]
    if vals.size <= k:
        return w > 0
    thr = np.partition(vals, vals.size - k)[vals.size - k]   # umbral del top-k
    return w >= thr
