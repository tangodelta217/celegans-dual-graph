"""Añade el TOST primario (delta=0.03) a data/processed/titular_real.json.

NO re-ejecuta el titular. Recalcula el TOST desde `per_seed_real_adv` ya guardado, con la MISMA
formula que `src/train/titular._equivalence_stats`, y lo añade como `H1_real_vs_random.tost_primary`
(el JSON ya guardaba solo el de robustez, delta=0.05, en `H1_real_vs_random.tost`). Idempotente.

Motivo (higiene D1, cruce de revisiones adversariales): que el SESOI primario del capitulo
(delta=0.03 -> tost_p=0.133, sin equivalencia) sea auditable directamente desde el JSON, sin recomputar.

Uso: .venv/Scripts/python.exe scripts/add_tost_primary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

JSON = Path(__file__).resolve().parents[1] / "data" / "processed" / "titular_real.json"
SESOI_PRIMARY = 0.03


def tost(adv: np.ndarray, sesoi: float) -> dict:
    """TOST de dos una-cara (idéntico a src/train/titular._equivalence_stats)."""
    mean = float(adv.mean())
    se = float(adv.std(ddof=1) / np.sqrt(len(adv)))
    df = len(adv) - 1
    p_lower = float(stats.t.sf((mean + sesoi) / se, df))   # H0: mu <= -delta
    p_upper = float(stats.t.cdf((mean - sesoi) / se, df))  # H0: mu >= +delta
    tost_p = max(p_lower, p_upper)
    return {"sesoi": sesoi, "p_lower": p_lower, "p_upper": p_upper,
            "tost_p": tost_p, "equivalence": tost_p < 0.05}


def main():
    d = json.loads(JSON.read_text(encoding="utf-8"))
    adv = np.asarray(d["per_seed_real_adv"], dtype=float)
    adv = adv[np.isfinite(adv)]
    res = tost(adv, SESOI_PRIMARY)
    d["H1_real_vs_random"]["tost_primary"] = res
    JSON.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"tost_primary (delta={SESOI_PRIMARY}): tost_p={res['tost_p']:.4f} "
          f"equivalence={res['equivalence']}  (capitulo: 0.133, sin equivalencia)")
    print(f"(robustez delta=0.05 ya en .tost: tost_p={d['H1_real_vs_random']['tost']['tost_p']:.4f})")


if __name__ == "__main__":
    main()
