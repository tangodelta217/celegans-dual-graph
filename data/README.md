# data/

Versionado de datos con **DVC** (no con git). Estructura (ver especificación I.7):

- `raw/` — descargas originales. **SOLO LECTURA.** Nunca se edita ni se sobrescribe.
  Cada fuente con su hash y procedencia documentados.
- `interim/` — pasos intermedios del pipeline.
- `processed/` — tensores finales versionados (`.npy` / `.npz` / `.parquet`).

## Estado (Fase 0)

Aún no hay datos reales: la Fase 0 trabaja con el **gusano sintético** (`src/synth/`),
que se genera de forma determinista a partir de una semilla y no necesita versionado de
datos. DVC se inicializa y se usa de verdad en la **Fase 1**, cuando lleguen el
conectoma, CeNGEN, el atlas y WormID.

## Inicializar DVC (Fase 1)

```bash
pip install dvc
dvc init
dvc add data/raw/<fuente>      # registra el dato crudo (read-only) con su hash
```
