"""Experimento de Fase 0: prueba de recuperación de pesos con seguimiento en MLflow.

Genera el gusano sintético para varias semillas, ajusta un modelo fresco a sus datos
(Nivel A = voltaje, Nivel B = calcio) y registra en MLflow las correlaciones de
recuperación. Comprueba los umbrales de la definición de hecho y devuelve código de
salida 1 si alguno falla.

Uso:
    python scripts/run_recovery.py
    python scripts/run_recovery.py recovery.n_steps=2000 seeds=[0,1]   # overrides

Config: configs/synth_recovery.yaml (OmegaConf). Los overrides de CLI son dotlist
estilo Hydra (`clave=valor`, `seccion.clave=valor`, `seeds=[0,1]`).

Nota de entorno: en Python 3.14 la CLI de Hydra (`@hydra.main`) falla por una
incompatibilidad con argparse; usamos OmegaConf directamente (el mismo backend de
configuración), que cubre carga de YAML + overrides. Ver README.

MLflow (local, offline): backend SQLite en results/mlflow.db. Inspeccionar con:
    mlflow ui --backend-store-uri sqlite:///results/mlflow.db
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
from omegaconf import OmegaConf

# Permite ejecutar el script directamente (añade la raíz del repo al path).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.synth.generator import SyntheticConfig, build_worm  # noqa: E402
from src.synth.recovery import recover_weights  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

_CONFIG_PATH = _REPO_ROOT / "configs" / "synth_recovery.yaml"


def _check_thresholds(res, thr) -> dict[str, bool]:
    return {
        "chem": res.corr_chem > thr["chem"],
        "gap": res.corr_gap > thr["gap"],
        "pep": res.corr_pep > thr["pep"],
    }


def _provenance() -> dict[str, str]:
    """Procedencia para atar cada run a una versión exacta de código y entorno."""
    prov = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    try:
        prov["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=_REPO_ROOT, text=True
        ).strip()
        prov["git_dirty"] = "true" if dirty else "false"
    except Exception:
        prov["git_commit"] = "unknown"
        prov["git_dirty"] = "unknown"
    return prov


def load_config():
    """Carga el YAML base y aplica overrides de CLI estilo dotlist."""
    cfg = OmegaConf.load(_CONFIG_PATH)
    overrides = OmegaConf.from_cli()
    return OmegaConf.merge(cfg, overrides)


def main() -> int:
    cfg = load_config()

    results_dir = _REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db_path = results_dir / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    synth_kwargs = OmegaConf.to_container(cfg.synth, resolve=True)
    recovery_kwargs = OmegaConf.to_container(cfg.recovery, resolve=True)
    thresholds = OmegaConf.to_container(cfg.thresholds, resolve=True)
    seeds = OmegaConf.to_container(cfg.seeds, resolve=True)

    all_pass = True
    summary: list[str] = []

    for seed in seeds:
        set_seed(int(seed))
        worm = build_worm(SyntheticConfig(seed=int(seed), **synth_kwargs))

        with mlflow.start_run(run_name=f"seed{seed}"):
            mlflow.log_params({f"synth.{k}": v for k, v in synth_kwargs.items()})
            mlflow.log_params({f"recovery.{k}": v for k, v in recovery_kwargs.items()})
            mlflow.log_param("seed", int(seed))
            # Procedencia (código + entorno) y snapshot exacto de la config resuelta.
            prov = _provenance()
            mlflow.log_params(prov)
            for tag in ("git_commit", "git_dirty"):
                mlflow.set_tag(tag, prov.get(tag, "unknown"))
            mlflow.log_text(OmegaConf.to_yaml(cfg), "config_resolved.yaml")
            mlflow.log_metrics({
                "worm.spectral_radius_fast": worm.meta["spectral_radius_fast"],
                "worm.peptidergic_contribution": worm.meta["peptidergic_contribution"],
                "worm.v_abs_max": worm.meta["v_abs_max"],
            })

            for observe in ("voltage", "calcium"):
                res = recover_weights(
                    worm, observe=observe, n_steps=int(recovery_kwargs["n_steps"]),
                    lr=float(recovery_kwargs["lr"]),
                    weight_decay=float(recovery_kwargs["weight_decay"]),
                    init_scale=float(recovery_kwargs["init_scale"]), seed=int(seed),
                )
                mlflow.log_metrics({
                    f"{observe}/corr_chem": res.corr_chem,
                    f"{observe}/corr_gap": res.corr_gap,
                    f"{observe}/corr_pep": res.corr_pep,
                    f"{observe}/final_loss": res.final_loss,
                })
                passed = _check_thresholds(res, thresholds[observe])
                all_pass = all_pass and all(passed.values())
                mlflow.log_metric(f"{observe}/all_pass", float(all(passed.values())))
                summary.append(
                    f"seed={seed} {observe:8s} chem={res.corr_chem:.4f} "
                    f"gap={res.corr_gap:.4f} pep={res.corr_pep:.4f} "
                    f"-> {'PASS' if all(passed.values()) else 'FAIL'}"
                )

    print("\n===== Resumen recuperación de pesos (Fase 0) =====")
    for line in summary:
        print(line)
    print("==================================================")
    print("RESULTADO GLOBAL:", "PASS" if all_pass else "FAIL")
    print(f"MLflow store: {tracking_uri}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
