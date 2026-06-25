"""Dinámica del grafo dual (paso discreto de Euler) y modelo de observación de calcio.

Implementa el núcleo de la Parte I de la especificación. Forma discreta (Euler), con
``W[j, i]`` = peso de la arista fuente ``j`` -> destino ``i`` (índice [source, target]),
de modo que la entrada a la neurona destino es ``phi(v) @ W``:

    v <- v + (dt/tau)     * (-v + Wc^T·phi(v) + gap(v) + Wp^T·s + b + u)
    s <- s + (dt/tau_pep) * (-s + phi(v))                      # estado peptidérgico lento
    r <- r + (dt/tau_ca)  * (-r + alpha*phi(v))                # estado del indicador de calcio
    c  = r                                                     # señal de calcio observada

donde:
    gap(v)_i = sum_j W_gap[i, j] (v_j - v_i)                   # acoplamiento eléctrico (laplaciano)
    I_pep_i  = sum_j W_pep[j, i] s_j                           # mensaje peptidérgico sobre A_pep

En Fase 2 ``use_peptidergic=False`` desactiva el canal peptidérgico (baseline anatómico).
En Fase 0 esta clase se usa tanto para *generar* datos sintéticos (con pesos conocidos
fijados como buffers) como para *recuperarlos* (con pesos como parámetros aprendibles).
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn

from src.model.graph import ConnectomeGraph

_NONLINEARITIES: dict[str, Callable[[Tensor], Tensor]] = {
    "tanh": torch.tanh,
    "softplus": torch.nn.functional.softplus,
    "identity": lambda x: x,
}


def _softplus_inverse(y: Tensor) -> Tensor:
    """Inversa de softplus: ``log(exp(y) - 1)`` (para ``y > 0``).

    Permite fijar pesos verdaderos no negativos en el parámetro en bruto, de modo que
    ``softplus(raw)`` reproduzca exactamente el valor deseado.
    """
    return torch.log(torch.expm1(y))


class CalciumObservation(nn.Module):
    """Modelo de observación de calcio: filtro paso-bajo de la activación.

    ``r <- r + (dt/tau_ca) (-r + alpha*phi(v))`` ; ``c = r``.

    Mantener este filtro como submódulo separado (a) respeta la arquitectura de la
    especificación (``CalciumObservation`` es un módulo con responsabilidad única) y
    (b) permite validar el kernel de calcio por separado (ver riesgos de Fase 2).
    """

    def __init__(self, dt: float, tau_ca: float, alpha: float = 1.0,
                 nonlinearity: str = "tanh") -> None:
        super().__init__()
        self.register_buffer("dt", torch.tensor(float(dt)))
        self.register_buffer("tau_ca", torch.tensor(float(tau_ca)))
        self.register_buffer("alpha", torch.tensor(float(alpha)))
        self._phi = _NONLINEARITIES[nonlinearity]

    def step(self, r: Tensor, phi_v: Tensor) -> Tensor:
        """Un paso de Euler del estado de calcio. ``phi_v`` = phi(v) ya evaluada."""
        return r + (self.dt / self.tau_ca) * (-r + self.alpha * phi_v)

    def observe(self, r: Tensor) -> Tensor:
        """Señal observada ``c`` a partir del estado interno ``r`` (identidad en Fase 0)."""
        return r


class DualGraphDynamics(nn.Module):
    """Núcleo recurrente restringido por el conectoma (paso discreto de la Parte I).

    Parámetros aprendibles (enmascarados por la estructura del grafo):
        raw_chem [N, N]  -> W_chem = raw_chem * a_chem            (signo libre)
        raw_gap  [N, N]  -> W_gap  = sym(raw_gap) * a_gap         (simétrico)
        raw_pep  [N, N]  -> W_pep  = raw_pep  * a_pep             (signo libre)
        bias     [N]                                              (tono basal)

    ``tau``, ``tau_pep``, ``tau_ca``, ``alpha`` y ``dt`` se mantienen fijos en Fase 0
    (la prueba de recuperación aprende solo pesos; ver decisión de la sesión).
    """

    def __init__(
        self,
        graph: ConnectomeGraph,
        dt: float = 0.5,
        tau: float = 1.0,
        tau_pep: float = 8.0,
        tau_ca: float = 2.5,
        alpha: float = 1.0,
        nonlinearity: str = "tanh",
        use_peptidergic: bool = True,
        use_gap: bool = True,
        nonneg_gap: bool = True,
    ) -> None:
        super().__init__()
        self.n = graph.n
        self.use_peptidergic = use_peptidergic
        self.use_gap = use_gap
        # Uniones gap como conductancias no negativas (spec I.2: W_gap >= 0).
        self.nonneg_gap = nonneg_gap
        self._phi = _NONLINEARITIES[nonlinearity]
        self.nonlinearity = nonlinearity

        # Máscaras fijas (buffers: se mueven con .to(device) pero no son parámetros).
        self.register_buffer("a_chem", graph.a_chem.to(torch.float32))
        self.register_buffer("a_gap", graph.a_gap.to(torch.float32))
        self.register_buffer("a_pep", graph.a_pep.to(torch.float32))
        self.register_buffer("sign_prior", graph.sign_prior.to(torch.float32))

        # Escalas temporales fijas.
        self.register_buffer("dt", torch.tensor(float(dt)))
        self.register_buffer("tau", torch.tensor(float(tau)))
        self.register_buffer("tau_pep", torch.tensor(float(tau_pep)))

        # Pesos aprendibles (parametrización en bruto; las propiedades aplican máscara/simetría).
        self.raw_chem = nn.Parameter(torch.zeros(self.n, self.n))
        self.raw_gap = nn.Parameter(torch.zeros(self.n, self.n))
        self.raw_pep = nn.Parameter(torch.zeros(self.n, self.n))
        self.bias = nn.Parameter(torch.zeros(self.n))

        # Observación de calcio.
        self.calcium = CalciumObservation(dt=dt, tau_ca=tau_ca, alpha=alpha,
                                          nonlinearity=nonlinearity)

    # ----- pesos efectivos (enmascarados) -----------------------------------
    @property
    def w_chem(self) -> Tensor:
        return self.raw_chem * self.a_chem

    @property
    def w_gap(self) -> Tensor:
        # Simétrico (uniones gap no dirigidas), no negativo (conductancias) y enmascarado.
        raw = torch.nn.functional.softplus(self.raw_gap) if self.nonneg_gap else self.raw_gap
        sym = 0.5 * (raw + raw.T)
        return sym * self.a_gap

    @property
    def w_pep(self) -> Tensor:
        return self.raw_pep * self.a_pep

    # ----- inicialización de pesos verdaderos (generador sintético) ----------
    @torch.no_grad()
    def set_true_weights(self, w_chem: Tensor, w_gap: Tensor, w_pep: Tensor,
                         bias: Tensor | None = None) -> None:
        """Fija los pesos a valores conocidos (uso del generador sintético).

        ``w_gap`` debe ser simétrico y no negativo. Con ``nonneg_gap`` se invierte el
        softplus para que la propiedad ``w_gap`` reproduzca exactamente el valor verdadero;
        las entradas fuera de la máscara se acotan (luego se enmascaran a cero).
        """
        self.raw_chem.copy_(w_chem)
        if self.nonneg_gap:
            self.raw_gap.copy_(_softplus_inverse(w_gap.clamp(min=1e-6)))
        else:
            self.raw_gap.copy_(w_gap)
        self.raw_pep.copy_(w_pep)
        if bias is not None:
            self.bias.copy_(bias)

    # ----- un paso de la dinámica -------------------------------------------
    def step(self, v: Tensor, s: Tensor, r: Tensor, u: Tensor
             ) -> tuple[Tensor, Tensor, Tensor]:
        """Un paso de Euler. Estados ``[B, N]``, entrada externa ``u`` ``[B, N]``.

        Euler explícito: todas las derivadas usan el estado al inicio del paso.
        """
        phi_v = self._phi(v)

        # Canal sináptico rápido:  (Wc^T phi(v))_i = sum_j Wc[j,i] phi(v_j) = (phi_v @ Wc)_i
        syn = phi_v @ self.w_chem

        # Acoplamiento gap (laplaciano):  sum_j Wg[i,j](v_j - v_i)
        if self.use_gap:
            wg = self.w_gap
            deg = wg.sum(dim=1)                     # [N]  grado ponderado por fila
            gap = v @ wg.T - v * deg                # (v @ Wg^T)_i = sum_j Wg[i,j] v_j
        else:
            gap = torch.zeros_like(v)

        # Canal peptidérgico lento:  I_pep_i = sum_j Wp[j,i] s_j = (s @ Wp)_i
        if self.use_peptidergic:
            i_pep = s @ self.w_pep
        else:
            i_pep = torch.zeros_like(v)

        dv = -v + syn + gap + i_pep + self.bias + u
        v_next = v + (self.dt / self.tau) * dv

        ds = -s + phi_v
        s_next = s + (self.dt / self.tau_pep) * ds

        r_next = self.calcium.step(r, phi_v)
        return v_next, s_next, r_next

    # ----- desenrollado de T pasos ------------------------------------------
    def forward(self, u_seq: Tensor, v0: Tensor | None = None,
                s0: Tensor | None = None, r0: Tensor | None = None
                ) -> dict[str, Tensor]:
        """Desenrolla la dinámica sobre ``u_seq`` ``[B, T, N]``.

        Devuelve un dict con trayectorias ``[B, T, N]``:
            'v' (voltaje latente), 's' (peptidérgico), 'r' (estado calcio), 'c' (observado).
        Los estados iniciales por defecto son cero (reposo).
        """
        if u_seq.dim() != 3:
            raise ValueError(f"u_seq debe ser [B, T, N]; recibido {tuple(u_seq.shape)}")
        b, t, n = u_seq.shape
        if n != self.n:
            raise ValueError(f"u_seq tiene N={n}; el modelo espera N={self.n}")

        device = u_seq.device
        v = torch.zeros(b, n, device=device) if v0 is None else v0
        s = torch.zeros(b, n, device=device) if s0 is None else s0
        r = torch.zeros(b, n, device=device) if r0 is None else r0

        vs, ss, rs, cs = [], [], [], []
        for k in range(t):
            v, s, r = self.step(v, s, r, u_seq[:, k, :])
            vs.append(v)
            ss.append(s)
            rs.append(r)
            cs.append(self.calcium.observe(r))

        return {
            "v": torch.stack(vs, dim=1),
            "s": torch.stack(ss, dim=1),
            "r": torch.stack(rs, dim=1),
            "c": torch.stack(cs, dim=1),
        }
