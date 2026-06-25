"""Barrido de robustez de la recuperación (caracterización, NO una puerta).

Mapea DÓNDE se degrada la recuperación de los tres pesos (W_chem, W_gap, W_pep) al
alejarse del régimen limpio e identificable, a lo largo de tres ejes:
  (a) ruido de observación creciente            (noise_std)
  (b) contribución peptidérgica decreciente     (pep_scale -> se mide la contribución real)
  (c) separación de escalas decreciente         (tau_pep/tau -> 1)

Se observa siempre por **calcio** (Nivel B, el canal realista y peor condicionado). La
config del OPTIMIZADOR de recuperación se mantiene FIJA en todo el barrido (ver
RECOVERY_CFG): así medimos dónde se rompe el *régimen*, no dónde se puede forzar al
optimizador. Esto es un disparador honesto, no un objetivo a optimizar.

Resultados -> MLflow (experimento 'synth_robustness') + figura en results/figures/.

Uso:
    python scripts/run_robustness.py
    python scripts/run_robustness.py n_opt=1000 seeds=[0,1]    # versión rápida (overrides)
"""

from __future__ import annotations

import dataclasses
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.synth.generator import SyntheticConfig, build_worm  # noqa: E402
from src.synth.recovery import recover_weights  # noqa: E402

# --- config FIJA del optimizador de recuperación (documentada; no se ajusta por punto) ---
RECOVERY_CFG = dict(observe="calcium", n_steps=2500, lr=0.05, lr_schedule="cosine")

# Régimen base (limpio e identificable). Trial largo para ser justos con tau_pep grande.
BASE = SyntheticConfig(n_steps=90)

# Ejes del barrido: (nombre, campo, niveles, función x para el eje).
AXES = {
    "noise": ("noise_std", [0.0, 0.02, 0.05, 0.1, 0.2, 0.4], lambda c, w: c.noise_std),
    "pep": ("pep_scale", [0.6, 0.4, 0.25, 0.15, 0.05, 0.0],
            lambda c, w: w.meta["peptidergic_contribution"]),
    "tau_sep": ("tau_pep", [16.0, 8.0, 4.0, 2.0, 1.5, 1.0],
                lambda c, w: c.tau_pep / c.tau),
}
XLABELS = {
    "noise": "ruido de observación (σ)",
    "pep": "contribución peptidérgica (frac. var. v)",
    "tau_sep": "separación de escalas  tau_pep / tau",
}


def _provenance() -> dict:
    prov = {"python_version": platform.python_version(),
            "torch_version": torch.__version__}
    try:
        prov["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    except Exception:
        prov["git_commit"] = "unknown"
    return prov


def run_axis(axis: str, seeds: list[int], n_opt: int) -> dict:
    field, levels, xfun = AXES[axis]
    out = {"x": [], "chem": [], "gap": [], "pep": []}  # listas de listas (por nivel x seed)
    for level in levels:
        xs, cc, cg, cp = [], [], [], []
        for seed in seeds:
            cfg = dataclasses.replace(BASE, seed=seed, **{field: level})
            try:
                worm = build_worm(cfg)
                res = recover_weights(worm, n_steps=n_opt,
                                      lr=RECOVERY_CFG["lr"],
                                      lr_schedule=RECOVERY_CFG["lr_schedule"],
                                      observe=RECOVERY_CFG["observe"], seed=seed)
                x = float(xfun(cfg, worm))
                xs.append(x); cc.append(res.corr_chem); cg.append(res.corr_gap); cp.append(res.corr_pep)
                with mlflow.start_run(run_name=f"{axis}_{field}={level}_seed{seed}"):
                    mlflow.log_params({"axis": axis, "varied": field, "level": level,
                                       "seed": seed, "x": x, **RECOVERY_CFG, "n_opt": n_opt})
                    mlflow.log_metrics({"corr_chem": res.corr_chem, "corr_gap": res.corr_gap,
                                        "corr_pep": _nan_to_num(res.corr_pep),
                                        "pep_contribution": worm.meta["peptidergic_contribution"]})
            except Exception as e:  # régimen degenerado (p. ej. tau_pep=tau inestable)
                print(f"[{axis}] level={level} seed={seed} FALLO: {e}")
                xs.append(float(xfun(dataclasses.replace(BASE, seed=seed, **{field: level}), None))
                          if axis != "pep" else float("nan"))
                cc.append(float("nan")); cg.append(float("nan")); cp.append(float("nan"))
        out["x"].append(float(np.nanmean(xs)))
        out["chem"].append(cc); out["gap"].append(cg); out["pep"].append(cp)
        print(f"[{axis}] x={out['x'][-1]:.3f}  chem={np.nanmean(cc):.4f} "
              f"gap={np.nanmean(cg):.4f} pep={np.nanmean(cp):.4f}")
    return out


def _nan_to_num(v):
    return float(v) if v == v else -1.0  # MLflow no acepta nan; -1 = no definido


def make_figure(results: dict, out_path: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, axis in zip(axs, AXES):
        r = results[axis]
        x = np.array(r["x"])
        for key, color in (("chem", "C0"), ("gap", "C1"), ("pep", "C2")):
            arr = np.array(r[key], dtype=float)  # [n_levels, n_seeds]
            mean = np.nanmean(arr, axis=1)
            std = np.nanstd(arr, axis=1)
            ax.errorbar(x, mean, yerr=std, marker="o", capsize=3, label=f"W_{key}", color=color)
        ax.axhline(0.95, ls="--", lw=0.8, color="gray", alpha=0.7)
        ax.set_xlabel(XLABELS[axis]); ax.set_ylabel("corr de recuperación")
        ax.set_title(axis); ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        if axis == "noise":
            ax.invert_xaxis() if False else None
    fig.suptitle("Robustez de la recuperación (canal calcio) — caracterización de Fase 0", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cli = OmegaConf.from_cli()
    n_opt = int(cli.get("n_opt", RECOVERY_CFG["n_steps"]))
    seeds = list(OmegaConf.to_container(cli.get("seeds", OmegaConf.create([0, 1, 2]))))

    db_path = _REPO_ROOT / "results" / "mlflow.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    mlflow.set_experiment("synth_robustness")

    print(f"Barrido de robustez | seeds={seeds} | n_opt={n_opt} | recovery={RECOVERY_CFG}")
    results = {axis: run_axis(axis, seeds, n_opt) for axis in AXES}

    fig_path = _REPO_ROOT / "results" / "figures" / "robustness_calcium.png"
    make_figure(results, fig_path)
    with mlflow.start_run(run_name="robustness_summary"):
        mlflow.log_params({**_provenance(), "seeds": str(seeds), "n_opt": n_opt, **RECOVERY_CFG})
        mlflow.log_artifact(str(fig_path), artifact_path="figures")
    print(f"\nFigura: {fig_path}")
    print(f"MLflow: sqlite:///{db_path.as_posix()} (experimento 'synth_robustness')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
