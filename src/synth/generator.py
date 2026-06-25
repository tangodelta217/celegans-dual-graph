"""Generador del "gusano sintético": grafo dual de juguete con pesos CONOCIDOS.

Es la verdad de campo de la Fase 0. Define un grafo dual pequeño (por defecto 20
neuronas) con ``W_chem``, ``W_gap``, ``W_pep`` conocidos, simula la dinámica de la
Parte I, pasa por el modelo de observación de calcio y (opcionalmente) añade ruido,
produciendo "trials de atlas" y "trazas espontáneas" sintéticas. Si el entrenamiento
no recupera estos pesos en datos limpios, el problema es el código, no la biología.

Diseño del régimen para que sea **identificable** (decisión de la sesión):
  - pesos en régimen estable (la dinámica no diverge): el radio espectral del mapa
    linealizado se reescala por debajo de ``spectral_target``;
  - ``tau_pep`` claramente separado de ``tau`` (canal lento vs rápido);
  - contribución peptidérgica no despreciable en los datos generados (se mide y se
    puede comprobar con :meth:`peptidergic_contribution`);
  - protocolo de estimulación con condiciones independientes suficientes: se estimula
    *cada* neurona (como hace el atlas real) para excitar todas las aristas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from src.model.dynamics import DualGraphDynamics
from src.model.graph import ConnectomeGraph
from src.utils.seed import set_seed


@dataclass
class SyntheticConfig:
    """Configuración del gusano sintético."""

    n_neurons: int = 20
    # Densidades de las máscaras (fracción de aristas presentes, sin diagonal).
    density_chem: float = 0.20
    density_gap: float = 0.10
    density_pep: float = 0.15
    # Escalas temporales (tau_pep >> tau).
    dt: float = 0.5
    tau: float = 1.0
    tau_pep: float = 8.0
    tau_ca: float = 2.5
    alpha: float = 1.0
    nonlinearity: str = "tanh"
    # Escala de los pesos antes del reescalado de estabilidad.
    chem_scale: float = 0.6
    chem_bias: float = 0.0      # sesgo excitatorio (>0) para reproducir desbalance excit:inhib
    gap_scale: float = 0.3      # gap > 0
    pep_scale: float = 0.6      # comparable a chem para que el canal pese
    bias_scale: float = 0.05
    spectral_target: float = 0.9  # radio espectral objetivo del mapa linealizado rápido
    # Protocolo de estimulación tipo atlas.
    stim_amplitude: float = 1.0
    stim_onset: int = 2          # paso en que arranca el pulso
    stim_duration: int = 20      # duración del pulso (pasos)
    n_steps: int = 80            # longitud de cada trial (pasos)
    # Trazas espontáneas (u = 0, init aleatorio).
    n_spontaneous: int = 8
    spontaneous_steps: int = 120
    spontaneous_init_scale: float = 0.3
    # Ruido de observación (0 = limpio, para la prueba de recuperación).
    noise_std: float = 0.0
    seed: int = 0


@dataclass
class SyntheticWorm:
    """Datos generados por el gusano sintético, con la verdad de campo adjunta."""

    config: SyntheticConfig
    graph: ConnectomeGraph
    w_chem_true: Tensor
    w_gap_true: Tensor
    w_pep_true: Tensor
    bias_true: Tensor
    # Atlas: u_seq y observaciones [K, T, N].
    atlas_u: Tensor
    atlas_v: Tensor
    atlas_c: Tensor
    stim_idx: Tensor              # [K] neurona estimulada por trial
    # Espontáneo: [R, T_r, N].
    spont_v: Tensor
    spont_c: Tensor
    meta: dict = field(default_factory=dict)


def _random_directed_mask(n: int, density: float, generator: torch.Generator) -> Tensor:
    """Máscara dirigida booleana [N, N] sin diagonal con la densidad dada."""
    m = torch.rand(n, n, generator=generator) < density
    m.fill_diagonal_(False)
    return m


def _random_symmetric_mask(n: int, density: float, generator: torch.Generator) -> Tensor:
    """Máscara simétrica booleana [N, N] sin diagonal (uniones gap)."""
    upper = torch.rand(n, n, generator=generator) < density
    upper = torch.triu(upper, diagonal=1)
    m = upper | upper.T
    return m


def _spectral_radius_fast(w_chem: Tensor, w_gap: Tensor, dt: float, tau: float,
                          use_gap: bool = True) -> float:
    """Radio espectral del mapa lineal rápido alrededor de v=0 (phi'(0)=1 para tanh).

    Jacobiano del paso de Euler del canal rápido en v=0:
        v_next = v + (dt/tau)(-v + Wc^T v + gap(v))
               = [ I + (dt/tau)( -I + Wc^T + Lgap ) ] v
    donde gap(v) = (Wg^T - diag(deg)) v.  Se usa solo como diagnóstico/reescalado.
    """
    n = w_chem.shape[0]
    eye = torch.eye(n)
    jac = -eye + w_chem.T
    if use_gap:
        deg = w_gap.sum(dim=1)
        jac = jac + (w_gap.T - torch.diag(deg))
    step = eye + (dt / tau) * jac
    eigvals = torch.linalg.eigvals(step)
    return float(eigvals.abs().max())


def _rescale_to_spectral_target(
    w_chem: Tensor, w_gap: Tensor, dt: float, tau: float, target: float,
    shrink: float = 0.9, max_iter: int = 500, tol: float = 1e-6,
) -> tuple[Tensor, Tensor, float]:
    """Contrae (w_chem, w_gap) hasta que el radio del mapa de Euler <= ``target``.

    No se puede usar un factor cerrado ``target/rho`` porque el radio
    ``rho = max|1 + (dt/tau)(-1 + lambda_J)|`` tiene un término aditivo invariante
    ``(1 - dt/tau)`` que no escala con los pesos. Contraer la conectividad lleva
    ``lambda_J -> 0`` y por tanto ``rho -> |1 - dt/tau|``, que para ``dt < tau`` (caso de
    interés) está por debajo de cualquier ``target`` razonable, de modo que el bucle
    converge. Devuelve los pesos reescalados y el radio final (garantizado <= target+tol).
    """
    rho = _spectral_radius_fast(w_chem, w_gap, dt, tau)
    it = 0
    while rho > target + tol and it < max_iter:
        w_chem = w_chem * shrink
        w_gap = w_gap * shrink
        rho = _spectral_radius_fast(w_chem, w_gap, dt, tau)
        it += 1
    if rho > target + tol:
        raise RuntimeError(
            f"No se pudo reescalar bajo el objetivo espectral ({rho:.4f} > {target}); "
            f"revisa dt/tau (piso del radio = |1 - dt/tau| = {abs(1 - dt / tau):.4f})."
        )
    return w_chem, w_gap, rho


def build_worm(config: SyntheticConfig) -> SyntheticWorm:
    """Construye el gusano sintético completo (estructura, pesos, atlas y espontáneo)."""
    set_seed(config.seed)
    g = torch.Generator().manual_seed(config.seed)
    n = config.n_neurons

    # --- estructura (máscaras fijas) ---
    a_chem = _random_directed_mask(n, config.density_chem, g)
    a_gap = _random_symmetric_mask(n, config.density_gap, g)
    a_pep = _random_directed_mask(n, config.density_pep, g)
    sign_prior = torch.zeros(n, dtype=torch.long)  # no se usa en Fase 0

    graph = ConnectomeGraph(a_chem=a_chem, a_gap=a_gap, a_pep=a_pep, sign_prior=sign_prior)

    # --- pesos verdaderos ---
    w_chem = (torch.randn(n, n, generator=g) * config.chem_scale + config.chem_bias) * a_chem.float()
    # gap simétrico y positivo.
    raw_gap = torch.rand(n, n, generator=g) * config.gap_scale
    raw_gap = 0.5 * (raw_gap + raw_gap.T)
    w_gap = raw_gap * a_gap.float()
    w_pep = torch.randn(n, n, generator=g) * config.pep_scale * a_pep.float()
    bias = torch.randn(n, generator=g) * config.bias_scale

    # --- reescalado de estabilidad del canal rápido ---
    # OJO: el radio del mapa de Euler es rho = max|1 + (dt/tau)(-1 + lambda_J)|, con un
    # término aditivo (1 - dt/tau) que NO escala con los pesos. Por eso un factor
    # cerrado target/rho NO fija el radio (bug detectado en revisión). Reescalamos
    # iterativamente (contracción geométrica de lambda_J hacia 0 => rho -> |1-dt/tau|),
    # garantizando rho_final <= spectral_target.
    w_chem, w_gap, rho_final = _rescale_to_spectral_target(
        w_chem, w_gap, config.dt, config.tau, config.spectral_target,
    )

    # --- modelo generador (pesos fijos conocidos) ---
    gen = DualGraphDynamics(
        graph, dt=config.dt, tau=config.tau, tau_pep=config.tau_pep,
        tau_ca=config.tau_ca, alpha=config.alpha, nonlinearity=config.nonlinearity,
        use_peptidergic=True, use_gap=True,
    )
    gen.set_true_weights(w_chem, w_gap, w_pep, bias)
    # w_gap se simetriza dentro del modelo; recuperamos el efectivo para guardar la verdad.
    w_gap_eff = gen.w_gap.detach().clone()

    with torch.no_grad():
        # --- atlas: estimular cada neurona (condiciones independientes) ---
        atlas_u, stim_idx = _build_atlas_stimuli(config)
        out = gen(atlas_u)
        atlas_v = out["v"].clone()
        atlas_c = out["c"].clone()

        # --- espontáneo: u = 0, init aleatorio ---
        spont_u = torch.zeros(config.n_spontaneous, config.spontaneous_steps, n)
        v0 = torch.randn(config.n_spontaneous, n, generator=g) * config.spontaneous_init_scale
        out_sp = gen(spont_u, v0=v0)
        spont_v = out_sp["v"].clone()
        spont_c = out_sp["c"].clone()

    # Puerta dura: si la dinámica generada no es finita, el régimen no sirve como
    # verdad de campo (no debe pasar nunca tras el reescalado espectral).
    if not bool(torch.isfinite(atlas_v).all() and torch.isfinite(atlas_c).all()):
        raise RuntimeError(
            f"Dinámica generada no finita (seed={config.seed}, rho_fast={rho_final:.4f}); "
            "régimen inestable."
        )

    # --- ruido de observación (opcional) ---
    if config.noise_std > 0:
        atlas_c = atlas_c + torch.randn(atlas_c.shape, generator=g) * config.noise_std
        spont_c = spont_c + torch.randn(spont_c.shape, generator=g) * config.noise_std

    pep_contrib = _peptidergic_contribution(gen, atlas_u)

    meta = {
        "spectral_radius_fast": rho_final,
        "finite": bool(torch.isfinite(atlas_v).all() and torch.isfinite(atlas_c).all()),
        "v_abs_max": float(atlas_v.abs().max()),
        "peptidergic_contribution": pep_contrib,
        "n_edges_chem": int(a_chem.sum()),
        "n_edges_gap": int(a_gap.sum()),
        "n_edges_pep": int(a_pep.sum()),
    }

    return SyntheticWorm(
        config=config, graph=graph,
        w_chem_true=gen.w_chem.detach().clone(), w_gap_true=w_gap_eff,
        w_pep_true=gen.w_pep.detach().clone(), bias_true=bias.clone(),
        atlas_u=atlas_u, atlas_v=atlas_v, atlas_c=atlas_c, stim_idx=stim_idx,
        spont_v=spont_v, spont_c=spont_c, meta=meta,
    )


def _build_atlas_stimuli(config: SyntheticConfig) -> tuple[Tensor, Tensor]:
    """Construye los estímulos del atlas: un trial por neurona, pulso conocido en ``i``."""
    n = config.n_neurons
    k = n  # una condición independiente por neurona
    u = torch.zeros(k, config.n_steps, n)
    stim_idx = torch.arange(n)
    on = config.stim_onset
    off = config.stim_onset + config.stim_duration
    for trial, i in enumerate(stim_idx):
        u[trial, on:off, i] = config.stim_amplitude
    return u, stim_idx


@torch.no_grad()
def _peptidergic_contribution(gen: DualGraphDynamics, atlas_u: Tensor) -> float:
    """Fracción de la varianza de ``v`` que desaparece al ablacionar el canal peptidérgico.

    Mide que la señalización peptidérgica NO es despreciable en los datos generados:
    se compara la trayectoria con y sin ``W_pep``. Valor en [0, 1] aprox.
    """
    out_full = gen(atlas_u)["v"]
    saved = gen.use_peptidergic
    gen.use_peptidergic = False
    out_abl = gen(atlas_u)["v"]
    gen.use_peptidergic = saved
    diff = (out_full - out_abl).pow(2).mean()
    denom = out_full.pow(2).mean()
    if denom == 0:
        return 0.0
    return float(diff / denom)
