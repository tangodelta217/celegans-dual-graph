# Especificación técnica del TFM — nivel de implementación

**Modelo dinámico restringido por conectoma de *C. elegans* con capa peptidérgica (grafo dual)**

Este documento concreta, fase por fase, *todo lo necesario* para ejecutar el TFM: la arquitectura global de referencia, los esquemas de datos, las ecuaciones, la configuración, los criterios de "hecho" y los puntos de control. La Parte I es la especificación maestra que todas las fases construyen; la Parte II es el desglose fase a fase; la Parte III son los apéndices operativos.

---

# Parte I — Arquitectura global de referencia

Todo el TFM construye, paso a paso, este único modelo. Cada fase enciende una parte.

## I.1 Variables de estado

Para `N` neuronas (empezar con `N ≈ 180` de la cabeza, que es donde existe el atlas):

| Variable | Forma | Significado |
|----------|-------|-------------|
| `v(t)` | `[N]` | "Voltaje"/activación latente (estado rápido) |
| `s(t)` | `[N]` | Estado peptidérgico lento (actividad filtrada paso-bajo) |
| `r(t)` | `[N]` | Estado interno del indicador de calcio |
| `c(t)` | `[N]` | **Señal de calcio observada** (lo que dan los datos) |
| `u(t)` | `[N]` | Entrada externa (estímulo optogenético; conocido en el atlas) |

## I.2 Grafos y parámetros

| Símbolo | Forma | Estado | Origen |
|---------|-------|--------|--------|
| `A_chem` | `[N,N]` ∈ {0,1} | **fijo** | Conectoma (sinapsis químicas, dirigido) |
| `W_chem` | `[N,N]` | aprendido (máscara `A_chem`) | Init y prior de signo desde CeNGEN |
| `A_gap` | `[N,N]` ∈ {0,1}, simétrico | **fijo** | Conectoma (uniones gap) |
| `W_gap` | `[N,N]` ≥ 0 | aprendido (máscara `A_gap`) | — |
| `A_pep` | `[N,N]` ∈ {0,1} | **fijo** | CeNGEN (co-expresión neuropéptido–receptor) |
| `W_pep` | `[N,N]` | aprendido, **disperso** (máscara `A_pep`, L1) | — |
| `tau`, `tau_pep`, `tau_ca` | escalar o `[N]` | fijo o aprendido | Restricción: `tau_pep >> tau` |
| `b` | `[N]` | aprendido | Sesgo/tono basal por neurona |
| `alpha`, `phi` | escalar / función | aprendido / fijo | Ganancia y no linealidad de observación |

El número de pesos no nulos lo fijan las máscaras: `W_chem` tiene tantos parámetros como sinapsis químicas entre las `N` neuronas (orden de miles), y `A_pep` puede admitir muchas más aristas candidatas (la señalización peptidérgica es densa), de ahí que la L1 sobre `W_pep` sea esencial.

## I.3 Ecuaciones de la dinámica

```text
# Forma continua (modelo de tasa):
tau     * dv_i/dt = -v_i + sum_j W_chem[j,i]*phi(v_j)        # entrada sináptica (rápida)
                         + sum_j W_gap[i,j]*(v_j - v_i)       # acoplamiento eléctrico
                         + I_pep_i                            # entrada peptidérgica (lenta)
                         + b_i + u_i
tau_pep * ds_i/dt = -s_i + phi(v_i)                           # actividad filtrada lenta
I_pep_i           = sum_j W_pep[j,i]*s_j                      # mensaje sobre A_pep
tau_ca  * dr_i/dt = -r_i + alpha*phi(v_i)                     # modelo de observación de calcio
c_i               = r_i + ruido

# phi: no linealidad (tanh o softplus). W_chem, W_gap, W_pep enmascaradas
#      por A_chem, A_gap, A_pep respectivamente.
```

Versión discreta (Euler, paso `dt` fijado por la tasa de imagen, p. ej. 2–6 Hz → `dt ≈ 0.17–0.5 s`), que es el **núcleo RNN restringido**:

```text
v <- v + (dt/tau)     * (-v + Wc^T·phi(v) + gap(v) + Wp^T·s + b + u)
s <- s + (dt/tau_pep) * (-s + phi(v))
r <- r + (dt/tau_ca)  * (-r + alpha*phi(v))
c  = r
```

`Wc^T·phi(v)` es un producto matriz-vector con `Wc` dispersa (máscara química); `gap(v)` es el término laplaciano de las uniones gap. La implementación natural es message passing en PyTorch Geometric, o productos dispersos directos si `N` es pequeño.

## I.4 Función de pérdida

```text
L = L_recon
  + lambda_pep  * ||W_pep||_1            # dispersión de la capa peptidérgica
  + lambda_sign * sum penalización_signo # coherencia con NT de CeNGEN
  + lambda_reg  * (||W_chem||^2 + ...)    # regularización suave

L_recon = MSE(c_pred, c_obs) + (1 - corr(c_pred, c_obs))   # sobre datos held-out
```

La penalización de signo castiga que `W_chem[j,i]` tenga signo incompatible con la identidad de neurotransmisor de `j` (p. ej., una neurona GABAérgica con conexión saliente excitatoria).

## I.5 Datos de entrenamiento (dos regímenes)

- **Atlas (supervisado):** cada "trial" activa una neurona `i` (`u` es un pulso conocido en `i`) y mide la respuesta de calcio del resto. El modelo simula la respuesta de la red y la compara con lo medido (signo, fuerza, latencia ya cuantificados en el dataset).
- **WormID espontáneo (autosupervisado):** ventanas temporales de actividad libre (`u = 0`); el modelo predice el siguiente paso (teacher forcing / desenrollado). Sirve para preentrenar las dinámicas antes de anclarlas con el atlas.

## I.6 Protocolo de evaluación

- **Split por pares de neuronas** (held-out de pares, *no* de tiempo): pares `(i,j)` del atlas que el modelo nunca vio.
- **Métricas:** AUC del signo de la respuesta, correlación de la fuerza, error de latencia, acierto en la dirección causal.
- **Baselines obligatorios:** (a) solo-anatómico (`W_pep` desactivada), (b) RNN no restringido (sin máscaras), (c) correlación/regresión lineal.
- **Múltiples semillas** (≥5) para todo resultado comparativo.

## I.7 Organización del repositorio

```text
tfm-celegans/
├── data/
│   ├── raw/            # descargas originales (solo lectura, hash registrado)
│   ├── interim/        # pasos intermedios
│   └── processed/      # tensores finales versionados (.npy / .npz / .parquet)
├── src/
│   ├── data/           # pipeline: build_registry, build_Achem, build_Apep, build_calcium
│   ├── model/          # ConnectomeGraph, DualGraphDynamics, CalciumObservation, LitModule
│   ├── train/          # bucle de entrenamiento, schedulers, teacher forcing
│   ├── eval/           # métricas, splits, ablaciones, lesiones in silico
│   ├── synth/          # generador de "gusano sintético" con pesos conocidos
│   └── viz/            # figuras
├── configs/            # YAML por experimento (Hydra/OmegaConf)
├── notebooks/          # EDA y análisis exploratorios
├── tests/              # pruebas unitarias del pipeline y el modelo
├── results/            # checkpoints, métricas, figuras (no en git; en DVC/artefactos)
├── environment.yml
└── README.md
```

## I.8 Esquema de configuración (un experimento = un YAML)

```yaml
data:
  neurons: head
  n_neurons: 180
  dt: 0.5
model:
  nonlinearity: tanh
  use_peptidergic: true      # false => baseline anatómico (Fase 2)
  use_gap: true
  tau: 1.0
  tau_pep: 8.0
  tau_calcium: 2.5
  alpha: 1.0
  learn_taus: false
loss:
  lambda_pep_l1: 1.0e-3
  lambda_sign: 1.0e-2
  lambda_reg: 1.0e-4
  recon: mse+corr
train:
  optimizer: adamw
  lr: 1.0e-3
  unroll_steps: 60
  grad_clip: 1.0
  epochs: 200
  pretrain_spontaneous: true
eval:
  split: by_pairs
  seeds: [0, 1, 2, 3, 4]
```

---

# Parte II — Las fases

Cada fase sigue la misma plantilla: **objetivo y criterio · entradas/salidas · arquitectura de la fase · desglose · especificaciones · herramientas · riesgos · definición de hecho · punto de control.**

---

## Fase 0 — Fundamentos, entorno y andamiaje (semanas 0–3)

**Objetivo y criterio.** Dejar por escrito hipótesis y métricas, montar el entorno reproducible, y construir el andamiaje que permite probar *todo el pipeline sobre datos sintéticos antes de tocar datos reales*. Criterio: el "gusano sintético" entrena de punta a punta y el modelo recupera los pesos conocidos.

**Entradas / Salidas.** Entra: bibliografía. Sale: documento de propuesta, repo + entorno, generador sintético y prueba de recuperación.

**Arquitectura de la fase.** El elemento clave es el **generador sintético** (`src/synth/`): se define un grafo dual de juguete (p. ej. 20 neuronas) con `W_chem`, `W_gap`, `W_pep` *conocidos*, se simula la dinámica de la Parte I, se pasa por el modelo de observación y se añade ruido, produciendo "trials de atlas" y "trazas espontáneas" sintéticas. Esto da una **verdad de campo** contra la que validar correctitud e identificabilidad: si el entrenamiento no recupera los pesos conocidos en datos limpios, el código tiene un error.

**Desglose.**
- *Semana 0–1:* lectura dirigida (atlas de propagación, conectoma de Cook, CC-LVM, modelo biofísico anatomía→actividad, CeNGEN, NeuroPAL, WormID). Una ficha de un párrafo por artículo → alimenta el estado del arte.
- *Semana 1–2:* redactar pregunta, H1/H0, métricas, alcance computacional y el documento de propuesta.
- *Semana 2–3:* repo, entorno, sistema de configuración (Hydra/OmegaConf), seguimiento de experimentos (W&B/MLflow), versionado de datos (DVC). Implementar el generador sintético y la prueba de recuperación de pesos.

**Especificaciones.**
- Entorno: Python 3.11, PyTorch ≥ 2.x, PyTorch Geometric, `torchdiffeq` (para la variante Neural ODE posterior), numpy/scipy/pandas, matplotlib, `pytest`, `hydra-core`, `wandb`.
- Test de recuperación: con 20 neuronas y datos sintéticos sin ruido, correlación entre pesos recuperados y verdaderos > 0.95.

**Herramientas.** Git, DVC, Hydra, Weights & Biases, pytest.

**Riesgos.** Perderse leyendo → time-box y la regla de "un párrafo por artículo". Sobre-ingeniería del andamiaje → mantener el generador sintético minimalista.

**Definición de hecho.** ☐ Propuesta escrita ☐ Repo+entorno reproducible ☐ Generador sintético ☐ Prueba de recuperación de pesos en verde.

**Punto de control.** ¿Hipótesis y métricas escritas y un pipeline que recupera pesos sintéticos? Si no, no avances.

---

## Fase 1 — Datos (semanas 3–7) · *la fase más traicionera*

**Objetivo y criterio.** Convertir tres fuentes heterogéneas en los tensores de la Parte I. Criterio: `A_chem`, `A_gap`, `sign_prior`, `A_pep`, y los tensores de calcio existen, están versionados y pasan los sanity checks.

**Entradas / Salidas.** Entra: conectoma, CeNGEN, atlas, WormID. Sale: el conjunto completo de artefactos de `data/processed/`.

**Arquitectura de la fase.** Un **pipeline determinista en forma de DAG**, donde cada paso es una función pura que lee artefactos versionados y escribe otro artefacto versionado (orquestado con DVC). El nodo raíz es el **registro de neuronas** (`neuron_registry`), que reconcilia las cuatro convenciones de nombres y define el subconjunto de trabajo; todo lo demás se indexa contra él.

**Desglose.**
- *Semana 3:* descargar y comprender los cuatro datasets (unidades, convenciones, cobertura).
- *Semana 3–4:* construir `neuron_registry` y fijar el subconjunto de trabajo (intersección conectoma ∩ CeNGEN ∩ atlas). **Empezar por aquí**; es el cuello de botella.
- *Semana 4–5:* construir `A_chem` (dirigida, conteo de sinapsis como peso inicial), `A_gap` (simétrica) y `sign_prior` desde la identidad de neurotransmisor de CeNGEN.
- *Semana 5–6:* construir `A_pep` a partir de la co-expresión neuropéptido–receptor de CeNGEN, usando las tablas publicadas de pares ligando–receptor de *C. elegans*.
- *Semana 6–7:* extraer del atlas los trials (estímulo `i` → respuesta de calcio del resto, con signo/fuerza/latencia) y de WormID las trazas espontáneas alineadas por identidad; preprocesar (ΔF/F, NaNs, recorte) y EDA con sanity checks.

**Especificaciones (esquemas de los artefactos).**

```text
neuron_registry.parquet
  columnas: canonical_name, idx (0..N-1), in_connectome, in_cengen,
            in_atlas, in_wormid, neurotransmitter, class, position_xyz

A_chem.npy        [N, N]  float  (conteo de sinapsis; dirigido i->j)
A_gap.npy         [N, N]  float  (simétrico)
sign_prior.npy    [N]     int    (+1 excit. / -1 inhib. / 0 desconocido)  [por NT de la fuente]
A_pep_mask.npy    [N, N]  bool   (arista i->j permitida)
peptide_receptor_pairs.parquet  (neuropeptide, receptor, source_ref)

atlas_trials.npz
  stim_idx        [K]            (neurona estimulada por trial)
  resp_traces     [K, T, N]      (respuesta de calcio; NaN donde no medido)
  resp_sign       [K, N]         (+1/-1/0)
  resp_amplitude  [K, N]
  resp_latency    [K, N]

spontaneous.npz
  traces          [R, T_r, N]    (R grabaciones; NaN donde no identificado)
  identified_mask [R, N]         (qué neuronas están identificadas por grabación)
```

Sanity checks: distribución de grados de `A_chem` coherente con la literatura; fracción de pares con conexión directa que el atlas considera funcionalmente conectados coherente con lo reportado; trazas de calcio sin saltos imposibles.

**Herramientas.** DVC, pandas/pyarrow, numpy, scipy, matplotlib.

**Riesgos.** Armonización de nombres → empezar por ella; **plan B documentado** de menos neuronas. Formato no trivial del atlas → reutilizar código del repositorio del artículo. Neuronas no identificadas en WormID → máscaras explícitas, nunca imputar.

**Definición de hecho.** ☐ `neuron_registry` ☐ `A_chem`/`A_gap`/`sign_prior` ☐ `A_pep_mask` ☐ tensores de calcio ☐ EDA + sanity checks ☐ borrador del capítulo de datos.

**Punto de control.** ¿Listos para alimentar el modelo? Si la armonización no cerró en la semana 7, **congela el subconjunto que tengas y avanza**. No optimices los datos más allá de "suficiente para entrenar".

---

## Fase 2 — Baseline solo-anatómico (semanas 7–11) · *la tesis mínima viable*

**Objetivo y criterio.** El corte vertical completo con `use_peptidergic: false`. Criterio: el modelo entrena de punta a punta, supera a los baselines triviales y **recupera los pesos del gusano sintético** (validación de pipeline). Al terminar, tienes trabajo presentable pase lo que pase.

**Entradas / Salidas.** Entra: artefactos de Fase 1 + generador sintético de Fase 0. Sale: modelo anatómico entrenado, baselines, tabla de métricas, figuras.

**Arquitectura de la fase (los módulos del modelo).**

```text
ConnectomeGraph        # contenedor inmutable de A_chem, A_gap, A_pep, sign_prior, índices
DualGraphDynamics      # implementa el paso discreto de la Parte I
  - synaptic_step()    # Wc^T·phi(v) (+ gap), con Wc enmascarada por A_chem
  - peptidergic_step() # Wp^T·s, enmascarada por A_pep   [DESACTIVADO en Fase 2]
CalciumObservation     # r <- r + (dt/tau_ca)(-r + alpha*phi(v)); c = r
LitModule (Lightning)  # forward = desenrollar T pasos; loss = recon + reg; logging
```

En Fase 2, `peptidergic_step` se desactiva por configuración: el modelo es puramente anatómico (`W_chem`, `W_gap`, observación de calcio).

**Desglose.**
- *Semana 7–8:* implementar `DualGraphDynamics` (canal sináptico + gap), `CalciumObservation` y el `forward` desenrollado. Validar contra el gusano sintético.
- *Semana 8–9:* bucle de entrenamiento, split por pares, métricas (AUC de signo, correlación de fuerza, error de latencia), logging y checkpoints.
- *Semana 9–10:* baselines de contraste: RNN no restringido (matriz densa, sin máscaras), correlación/regresión lineal.
- *Semana 10–11:* ajuste básico de hiperparámetros, tabla de resultados, figuras, borrador del capítulo de método.

**Especificaciones (entrenamiento).**
- Optimizador AdamW, `lr` 1e-3 con scheduler coseno; `grad_clip` 1.0.
- Desenrollado: `unroll_steps` ≈ 40–80 pasos; batch = conjunto de trials del atlas.
- Inicialización de `W_chem`: proporcional al conteo de sinapsis con el signo del prior de CeNGEN.
- Forma de los tensores en el forward: estado `[B, N]`, salida `c_pred` `[B, T, N]`.

**Herramientas.** PyTorch, PyTorch Geometric (o productos dispersos), PyTorch Lightning, W&B.

**Riesgos.** Inestabilidad de entrenamiento → empezar discreto y simple, normalizar, recortar gradiente. Calcio mal modelado → validar el kernel por separado con señales de prueba.

**Definición de hecho.** ☐ Modelo anatómico end-to-end ☐ Recuperación sintética OK ☐ Baselines ☐ Tabla de métricas + figuras ☐ Borrador del método.

**Punto de control (el más importante).** ¿Funciona el corte vertical y da métricas razonables? Si no, conviene simplificar la dinámica antes de añadir nada. **No se avanza a la Fase 3 hasta que esto esté sólido**, momento en el que ya existe un MVP defendible.

---

## Fase 3 — El grafo dual (semanas 11–17) · *el núcleo de la contribución*

**Objetivo y criterio.** Encender la capa peptidérgica (`use_peptidergic: true`) y resolver el experimento titular: ¿el grafo dual predice el atlas mejor que el modelo anatómico? Criterio: el experimento de comparación está cerrado, con análisis estadístico y múltiples semillas, *sea cual sea el desenlace*.

**Entradas / Salidas.** Entra: el modelo anatómico de Fase 2. Sale: modelo dual entrenado, experimento de comparación, figuras del resultado principal.

**Arquitectura de la fase.** Se activa `peptidergic_step` (canal lento sobre `A_pep`) y el estado pasa a ser `(v, s, r)`. Se añade a la pérdida la L1 sobre `W_pep` y el `lambda_sign`. La novedad técnica es el **acoplamiento de dos escalas temporales** (`tau` rápido, `tau_pep` lento) en un mismo paso recurrente, y el **enmascarado biológico** de `W_pep` por co-expresión.

**Desglose.**
- *Semana 11–12:* implementar `peptidergic_step`, el estado lento `s`, la L1 y el prior de signo. Validar de nuevo contra un gusano sintético que *sí* tenga capa peptidérgica.
- *Semana 12–14:* entrenamiento del modelo completo. Estrategia de dos fuentes: preentrenar en actividad espontánea (autosupervisado) y afinar con el atlas; comparar contra entrenamiento conjunto. Ajustar `tau_pep`, `lambda_pep_l1`, `lambda_sign`.
- *Semana 14–16:* el experimento titular: grafo dual vs solo-anatómico en test, con intervalos de confianza, test estadístico apropiado y ≥5 semillas; curvas de aprendizaje y sensibilidad.
- *Semana 16–17:* consolidación, tabla y figuras del resultado principal, borrador del capítulo de resultados.

**Especificaciones.**
- Barrido recomendado: `tau_pep ∈ {4, 8, 16}`, `lambda_pep_l1 ∈ {1e-4, 1e-3, 1e-2}`, `lambda_sign ∈ {0, 1e-2}`.
- Criterio de dispersión sano: tras la L1, la fracción de aristas peptidérgicas activas debe ser pequeña (interpretable), no toda la máscara.
- Métrica de la comparación: mejora relativa en AUC de signo y correlación de fuerza sobre el baseline anatómico, con su intervalo de confianza por bootstrap sobre semillas.

**Herramientas.** Las de Fase 2 + utilidades de bootstrap/estadística (scipy.stats).

**Riesgos.** Que el grafo dual **no** mejore → es un resultado válido; con la hipótesis formulada para ambos desenlaces, investigar *por qué* (quizá el atlas captura efectos que ni la anatomía ni los péptidos predichos cubren). No-identificabilidad/sobreajuste → L1, regularización, validación robusta y múltiples semillas; el test sintético detecta fugas.

**Definición de hecho.** ☐ Modelo dual entrenado ☐ Recuperación sintética con capa peptidérgica ☐ Experimento de comparación con estadística y semillas ☐ Figuras del resultado principal ☐ Borrador de resultados.

**Punto de control.** ¿Resultado principal cerrado (sea cual sea)? Decide cuánto de la Fase 4 invertir según lo que tengas.

---

## Fase 4 — Validación y análisis (semanas 17–20)

**Objetivo y criterio.** Ir de "predice mejor" a "entendemos qué aprendió y es robusto". Criterio: estudios de ablación, lesiones in silico validadas contra literatura, e interpretabilidad de los pesos peptidérgicos.

**Entradas / Salidas.** Entra: el modelo dual de Fase 3. Sale: ablaciones, análisis de interpretabilidad, robustez, capítulo de validación.

**Arquitectura de la fase.** Un **arnés de evaluación** (`src/eval/`) que toma un checkpoint y produce: (a) la matriz de ablaciones, (b) el módulo de **lesión in silico** (poner a cero las salidas de una neurona y medir el cambio predicho en la red), y (c) el análisis de interpretabilidad (comparar `W_pep` aprendida con pares ligando–receptor conocidos y cuantificar predicciones "inalámbricas" donde `A_chem = 0` pero el modelo predice respuesta, como reporta el atlas).

**Desglose.**
- *Semana 17–18:* ablaciones del modelo: quitar `W_pep` (cuantifica su contribución), variar `tau_pep` y la densidad de la máscara, quitar el prior de signo.
- *Semana 18–19:* lesiones in silico: ablacionar/estimular neuronas individuales y comparar con experimentos de ablación publicados; listar las neuronas que el modelo predice como críticas.
- *Semana 19–20:* interpretabilidad y robustez: inspeccionar los pesos peptidérgicos aprendidos (¿coinciden con biología?, ¿predicen señalización sin cable?), y generalización entre individuos/laboratorios usando la diversidad de WormID.

**Especificaciones.**
- Matriz de ablaciones: una fila por configuración (`-W_pep`, `-sign`, `-gap`, `tau_pep` variado, `A_pep` aleatorizada como control negativo), con su métrica en test.
- Control negativo clave: una `A_pep` *aleatoria* con la misma densidad debe rendir peor que la `A_pep` biológica de CeNGEN — esto demuestra que la restricción de expresión aporta señal, no solo más parámetros.

**Herramientas.** Las anteriores + librerías de visualización para figuras de interpretabilidad.

**Riesgos.** Alcance infinito → priorizar las 2–3 validaciones más vistosas (la lesión in silico y el control negativo de `A_pep`); el resto va a "trabajo futuro".

**Definición de hecho.** ☐ Matriz de ablaciones ☐ Lesiones in silico vs literatura ☐ Control negativo de `A_pep` ☐ Interpretabilidad de `W_pep` ☐ Robustez ☐ Capítulo de validación.

**Punto de control.** ¿Evidencia de *qué* aprendió el modelo y de que es robusto, no solo de que predice?

---

## Fase 5 — Cierre, redacción intensiva y defensa (semanas 20–26)

**Objetivo y criterio.** Ensamblar la memoria (mayormente ya redactada), pulir y defender. Criterio: memoria entregada, repositorio reproducible desde cero, defensa ensayada.

**Entradas / Salidas.** Entra: todos los borradores de capítulo y figuras. Sale: memoria final, repo reproducible, presentación.

**Arquitectura de la fase (estructura de la memoria).**

```text
1. Introducción            problema estructura→función; hueco; contribución
2. Estado del arte         conectoma, atlas, modelos previos, CeNGEN (de las fichas)
3. Datos y preprocesado    fuentes, armonización, construcción de matrices
4. Método                  arquitectura del grafo dual (Parte I de este documento)
5. Resultados              baseline, experimento titular dual vs anatómico
6. Validación              ablaciones, lesiones in silico, interpretabilidad
7. Discusión               qué significa; relación con el hallazgo del atlas
8. Limitaciones y futuro   calcio como proxy, variabilidad, identificabilidad,
                           alcance a la cabeza; graph-ODE, VAE, gemelo digital
9. Conclusiones
```

**Desglose.**
- *Semana 20–22:* ensamblaje; escribir lo que falta (resumen, discusión, conclusiones, limitaciones y futuro).
- *Semana 22–24:* pulido de figuras, tablas y referencias; coherencia de notación y narrativa; revisión del tutor/a; reproducibilidad final (que el repo corra desde cero, README, instrucciones).
- *Semana 24–26:* presentación de defensa, ensayo de la charla y de las preguntas probables, y **buffer** para imprevistos.

**Especificaciones (lista mínima de figuras).**
1. Esquema de la arquitectura del grafo dual.
2. Pipeline de datos y construcción de matrices.
3. Resultado titular: dual vs anatómico vs baselines (con barras de error).
4. Matriz de ablaciones.
5. Lesión in silico vs literatura.
6. Interpretabilidad: `W_pep` aprendida vs pares ligando–receptor conocidos.

**Herramientas.** LaTeX/Overleaf o Markdown→PDF; gestor de referencias (Zotero); el repo final con DVC.

**Riesgos.** Subestimar el ensamblaje → por eso redactaste de forma incremental. Experimentos a repetir → el buffer está para eso.

**Definición de hecho.** ☐ Memoria completa ☐ Repo reproducible desde cero ☐ Presentación ☐ Defensa ensayada.

**Punto de control.** Memoria entregada y defensa ensayada.

---

# Parte III — Apéndices operativos

## III.1 Tabla de hiperparámetros y rangos de partida

| Hiperparámetro | Rango sugerido | Notas |
|----------------|----------------|-------|
| `dt` | 0.17–0.5 s | Fijado por la tasa de imagen |
| `tau` (rápido) | 0.5–2.0 | Escala sináptica |
| `tau_pep` (lento) | 4–16 | Debe cumplir `tau_pep >> tau` |
| `tau_calcium` | 1.5–3.0 | Cinética del indicador GCaMP |
| `lr` | 1e-4–3e-3 | AdamW + coseno |
| `unroll_steps` | 40–80 | Equilibrio memoria/horizonte |
| `lambda_pep_l1` | 1e-4–1e-2 | Controla la dispersión de `W_pep` |
| `lambda_sign` | 0–1e-2 | Coherencia con CeNGEN |
| `grad_clip` | 0.5–1.0 | Estabilidad |
| `seeds` | ≥5 | Obligatorio para comparaciones |

## III.2 Matriz de experimentos (configuración × ablación)

| Experimento | `use_peptidergic` | `A_pep` | Prior de signo | Propósito |
|-------------|-------------------|---------|----------------|-----------|
| Baseline anatómico | false | — | sí | MVP (Fase 2) |
| RNN no restringido | n/a | sin máscaras | no | ¿aporta la estructura? |
| Correlación/lineal | n/a | — | — | baseline trivial |
| **Grafo dual** | true | CeNGEN | sí | resultado titular (Fase 3) |
| Dual sin signo | true | CeNGEN | no | ¿ayuda el prior? |
| Dual `A_pep` aleatoria | true | aleatoria | sí | control negativo (Fase 4) |
| Dual `tau_pep` variado | true | CeNGEN | sí | sensibilidad temporal |

## III.3 Variante de extensión (si sobra tiempo)

Sustituir el paso discreto por un **Neural ODE en grafo** (`torchdiffeq`): integra las ecuaciones continuas de la Parte I con un solver adaptativo, maneja mejor el muestreo irregular y las dos escalas temporales, y permite comparar precisión vs coste frente al RNN. La máscara biológica y la pérdida no cambian; solo el integrador. Alternativa: un **VAE secuencial** que trate `v` como latente con encoder→dinámica→decoder, como comparación de identificabilidad.

---

*Este documento es la especificación maestra. El siguiente paso natural es generar el repositorio inicial con las clases del modelo, el generador sintético y la prueba de recuperación de pesos ya ejecutables.*
