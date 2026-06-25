# Modelo dinámico de *C. elegans* restringido por el conectoma (grafo dual)

Modelo de la actividad neuronal de *C. elegans* anclado al conectoma, con una segunda
capa de señalización **peptidérgica** ("inalámbrica") cuyas aristas posibles restringe la
co-expresión neuropéptido–receptor de CeNGEN. El objetivo supervisado es el atlas de
propagación de señal de Randi et al. (2023): signo, amplitud y máscara de pares medidos.

Este repositorio contiene el código, la configuración y los materiales de reproducibilidad
del Trabajo de Fin de Máster (Máster Universitario en Inteligencia Artificial).

## Pregunta de investigación e hipótesis

La hipótesis se planteó falsable en ambos sentidos:

- **H1** — integrar la capa peptidérgica restringida por expresión predice el atlas de
  propagación *mejor* que un modelo basado solo en la anatomía.
- **H0** — no lo mejora, lo que indicaría que el atlas captura efectos que ni la anatomía
  ni los péptidos predichos cubren.

## Resultados

- **H1 se respondió en sentido negativo, y la conclusión generaliza más allá del péptido.**
  A la resolución del atlas de propagación y con los modelos nulos empleados, la topología
  específica del cableado —tanto peptidérgica como química— no muestra valor predictivo
  detectable por encima de su grado. El desenlace se interpreta como un **límite de
  observabilidad** del estadístico de respuesta, no como una equivalencia estricta, y es un
  resultado legítimo y reportado con honestidad.
- **La identidad molecular sí contiene señal específica del signo.** La expresión de
  receptores postsinápticos predice el signo de la propagación con un AUC en torno a 0,62 y
  generaliza a neuronas no vistas (partición por neurona). La señal es específica de los
  receptores frente a un panel aleatorio de no receptores de igual tamaño (ΔAUC ≈ +0,023;
  *p* ≈ 0,03). El efecto es modesto pero robusto a un control anti-fuga estricto.

## Estructura del repositorio

```
src/            Código del modelo y del procesamiento de datos
  data/         Registro de neuronas, conectomas A_chem/A_gap, sign_prior, máscara A_pep
  model/        Grafo del conectoma, dinámica de grafo dual, observación de calcio
  synth/        Generador sintético + prueba de recuperación de pesos
  train/        Bucles de entrenamiento (MVP anatómico, titular dual) y pérdida
  eval/         Métricas y modelos nulos
configs/        Configuración por experimento (YAML, OmegaConf)
scripts/        Puntos de entrada de cada experimento y generación de figuras
tests/          Pruebas unitarias del pipeline de datos y de la dinámica
data/           Manifiesto de fuentes (SOURCES.md) y punteros DVC (los datos no van en git)
thesis/         Pre-registros de los contrastes decisivos
especificacion_tfm_celegans.md   Especificación técnica (arquitectura, ecuaciones, fases)
```

## Datos

Las cinco fuentes públicas, con su versión y su licencia, están documentadas en
[`data/SOURCES.md`](data/SOURCES.md). El conectoma procede de Cook et al. (2019); la
identidad de neurotransmisor y la expresión, de CeNGEN (Taylor et al., 2021) y del atlas de
Wang et al. (2024); el conectoma peptidérgico, de Ripoll-Sánchez et al. (2023); y el atlas
de propagación, de Randi et al. (2023). Los datos en crudo **no se redistribuyen** (se
respetan las licencias de origen): el repositorio versiona únicamente los punteros DVC y sus
huellas, y `data/raw/` es de solo lectura.

## Reproducción

```bash
# 1. Entorno (Python 3.14)
python -m venv .venv
.venv\Scripts\activate          # En Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Recuperar los datos versionados (según data/SOURCES.md)
dvc pull

# 3. Ejecutar los experimentos (cada script fija su semilla)
python scripts/build_phase1.py            # Construye los artefactos de Fase 1
python scripts/train_mvp.py               # Modelo anatómico de referencia
python scripts/titular.py                 # Experimento principal sobre dato real
python scripts/triage_prior.py            # Aleatorización del esqueleto químico
python scripts/triage_sign_neuron.py      # Signo desde expresión (partición por neurona)
python scripts/triage_sign_receptors_v2.py# Especificidad de receptores (control corregido)

# 4. Figuras y análisis exploratorio
python scripts/fig_tfm.py
python scripts/eda_phase1.py

# 5. Pruebas
pytest
```

Toda cifra del trabajo es reproducible de forma determinista fijando la semilla
correspondiente. El seguimiento de experimentos se realiza con MLflow local (backend SQLite).

## Entorno

Windows 11 · Intel Core i5-14600K · 64 GB de RAM · NVIDIA RTX 4070 Ti (12 GB, CUDA 12.6) ·
Python 3.14 · PyTorch 2.9.0. Las versiones exactas están fijadas en
[`requirements.txt`](requirements.txt).

## Autoría

Mariano Millañanco Fernández. Trabajo de Fin de Máster, Máster Universitario en Inteligencia
Artificial (UTAMED). Director: Pablo Manuel Berná Larrosa.

## Licencia

Código y documentación bajo licencia [MIT](LICENSE). Los datos de terceros conservan sus
licencias de origen (ver [`data/SOURCES.md`](data/SOURCES.md)) y no se redistribuyen.
