# Pre-registro — Batería de triage (pivote de encuadre IA)

> **Congelado el 2026-06-23 ANTES de ejecutar y de mirar resultados.** Decisión conjunta
> autor + director (revisor adversarial). Disciplina heredada de Fase 3: **una ronda por idea,
> criterio congelado de antemano, el "no-go" se acepta como información** (no se prueban variantes
> hasta forzar el positivo). Cualquier desviación se documenta como tal.
>
> Origen: catálogo de 6 ideas (A–F) de TFM con encuadre IA-céntrico. Reconocimiento de datos/código
> (2026-06-23) estableció que **NO hay series temporales (T×N) en disco** → las ideas B (NRI),
> C (world models) y D (interp. temporal) requieren un prerequisito de ingeniería de datos
> (streaming DANDI 000776 + loader NWB, inexistente) y **NO son triage barato**: quedan EN ESPERA.
> Ejecutables hoy con dato local: **A (valor del prior estructural) y E (signo desde expresión)**.
> F (connectome-constrained en tarea) es revisión de diseño/literatura (escritorio), en paralelo.

---

## TRIAGE A — Valor del prior estructural (conectoma QUÍMICO)

**Pregunta de IA.** ¿Cuánto vale restringir el modelo con la topología química *correcta* frente a
una aleatoria de mismo grado, manteniendo la capacidad constante? Es la pregunta de *inductive
biases* con ground-truth del prior verdadero.

**Pregunta VIRGEN (no es Fase 3).** Fase 3 aleatorizó solo el overlay **peptidérgico** (`A_pep`).
Aquí se aleatoriza el **esqueleto químico** (`A_chem`), la estructura anatómica más fuerte y nunca
testeada contra un nulo. Pronóstico a priori: si algo bate un nulo de grado, es esto.

**Diseño (aísla TOPOLOGÍA de CAPACIDAD).**
- **real:** máscara `A_chem` real `(A_chem>0)`, 2100 aristas dirigidas.
- **nulo:** ensemble de **8** aleatorizaciones `directed_degree_preserving` de la máscara `A_chem`
  (preserva in/out-degree por nodo ⇒ **misma capacidad**, mismo nº de aristas).
- **Constante en ambos:** `A_gap` real, `sign_prior` real, mismo esquema de init
  (`init_w_chem_from_prior` con signo sobre la máscara correspondiente, **sin** usar el conteo de
  sinapsis — el conteo es enriquecimiento aparte, fuera de alcance del triage), mismos
  hiperparámetros, mismos splits por par, mismo `n_steps`. Entrenador: MVP anatómico
  (`train_response_model`, `use_peptidergic=False`).
- **Curva de fidelidad (CONFIRMATORIA, no puerta):** fidelidad `f` ∈ {1.0, 0.0, 0.75, 0.5, 0.25}
  (se ejecutan los extremos 1.0 y 0.0 PRIMERO para leer el GO/NO-GO temprano). A fidelidad `f` se
  conservan `round(f·E)` aristas reales y el resto se rellena con aristas de una aleatorización de
  grado (capacidad = E en todo punto). f=1.0 = real exacta; f=0.0 = nulo de grado exacto.
- **Semillas:** 10 (0–9). **Split por pares** `test_frac=0.2`, fijo por semilla, idéntico para todos
  los grafos de esa semilla. Ensemble nulo con `rand_seed0=2000..2007`.

**Métrica.** **PRIMARIA = `sign_auc`** (canal más informativo del atlas, held-out, significativos).
**Co-reportada = `amp_corr_significant`** (si el efecto aparece en amplitud y no en signo, es
hallazgo, se reporta). Contraste pareado por semilla: `Δ = métrica(real, f=1.0) − media(ensemble nulo, f=0.0)`.

**Estadística.** t-test de una muestra (Δ vs 0) + Wilcoxon (robustez); **CI95 bootstrap** (percentil,
10 000 remuestreos, semilla 12345); **se reporta el tamaño de efecto CRUDO** (Δ AUC) junto al test.

**Regla de decisión (CONGELADA) — detección separada de monotonía (afinación del director):**
- **GO:** `real` supera al nulo de grado **a fidelidad 100 %** con **ΔAUC ≥ 0.03** **y CI95 bootstrap
  que excluye 0**. La FORMA de la curva (75/50/25 %) se reporta como evidencia **confirmatoria**, NO
  como condición de GO (la monotonía se rompe por ruido en puntos intermedios sin que falte señal —
  lección del ER).
- **NO-GO:** `real ≈ nulo` a 100 % fidelidad (CI incluye 0) → **"el valor del prior se reduce a su
  grado"** = pivote publicable (afirmación sobre priors estructurales), NO fracaso.

**SESOI.** δ = **0.03** = mínimo de mejora de AUC considerado **predictivamente relevante**
(no solo superable); mismo δ conservador que el primario de Fase 3. Se reporta el Δ crudo + CI para
que el tamaño de efecto sea interpretable, no solo el binario del test.

**Coste.** Reutiliza el MVP + nulos. ~240 entrenamientos (10 semillas × [1 real + 8 nulo a f=0 +
3 fidelidades × 5]). Extremos primero ⇒ GO/NO-GO legible temprano. Desacoplado (GPU).
Script: `scripts/triage_prior.py` → `data/processed/triage_prior.json`.

---

## TRIAGE E — Predicción de signo desde expresión génica

**Pregunta de IA.** ¿Pueden las features de expresión (receptores postsinápticos) predecir el
**signo** de la propagación mejor que la regla ingenua del neurotransmisor presináptico?

**Diseño (model-free, CPU).**
- **Objetivo:** signo del atlas en pares **significativos** (`category==1`, signo conocido ±1),
  clasificación binaria excit(+)/inhib(−).
- **Baseline ingenuo:** score = `sign_prior[i]` (signo del NT de la neurona FUENTE i). AUC contra el
  signo verdadero del atlas.
- **Upgrade:** regresión logística L2 (C por CV interna 5-fold) con features = `sign_prior[i]` ⊕
  **expresión postsináptica de j** (vector de genes CeNGEN de la clase de j, del CSV local
  `cengen_021821_threshold2.csv`). El signo del glutamato es postsináptico (canal de cloruro vs
  catiónico) ⇒ la expresión de receptores de j es la feature biológicamente correcta.
- **Evaluación:** held-out por pares (`test_frac=0.2`, mismas semillas 0–9 que A). `ΔAUC = AUC(upgrade)
  − AUC(baseline)` pareado por semilla; CI95 bootstrap.

**Regla de decisión (CONGELADA).**
- **GO:** (a) la regla ingenua ya da **AUC ≥ 0.60** (hay señal de signo) **y** (b) la expresión añade
  **ΔAUC ≥ 0.03 con CI95 que excluye 0** (hay margen para que el ML aporte → una GNN sobre expresión
  + grafo es proyecto defendible).
- **NO-GO suave:** regla ingenua **≥ 0.75** y expresión añade ~0 (CI incluye 0) → sin margen para ML;
  pivotar.
- **NO-GO duro:** nada predice el signo (regla ≈ 0.5 **y** expresión añade ~0) → observable de signo
  demasiado ruidoso.

**Coste.** Muy bajo (logística sobre datos ya en disco; sin GPU). Script: `scripts/triage_sign.py`
→ `data/processed/triage_sign.json`.

---

## Reglas transversales de integridad
- Umbrales **congelados antes** de correr (este documento, pre-resultados).
- **Una ronda por idea.** No se prueban variantes del mismo triage hasta forzar el positivo.
- El **no-go se acepta como información** (a menudo es un hallazgo sobre el sistema).
- Triage ambiguo (ni claramente go ni no-go) se reporta **como ambiguo**, no se redondea.
- Al terminar A y E: tabla de vuelta (ΔAUC real-vs-nulo a cada fidelidad + efecto crudo + CI para A;
  regla vs regla+expresión para E) → evaluación conjunta autor + director antes de pasar a proyecto
  completo de la(s) ganadora(s), con su propio pre-registro.

## Estado de las ideas en espera
- **B, C, D:** EN ESPERA. Requieren prerequisito de datos (streaming DANDI 000776 + loader NWB,
  inexistente). Solo se scopearán si A **y** E salen planos y se decide que hace falta el observable
  temporal.
- **F:** revisión de diseño/literatura en paralelo (escritorio, sin GPU): identificar ≥1 tarea de
  *C. elegans* con datos y no trivial donde tenga sentido preguntar si la topología ayuda.

---

## Adenda 2026-06-23 — RECEPTOR-PANEL de E (refinamiento mecanístico, congelado pre-resultados)
> E salió **GO** (signo desde expresión, generaliza a neuronas nuevas, leakage≈0). Esta adenda decide
> el **titular exacto del acto 3**: ¿la señal es de los RECEPTORES específicamente, o de cualquier
> conjunto de N genes (identidad de tipo celular)? Congelado ANTES de generar `triage_sign_receptors.json`.

**Diseño — 3 condiciones (no 2), bajo el MISMO split por neurona honesto (by_j, 20 semillas) que el
desempate de E.** Features = `sign_prior[i]` ⊕ (subconjunto de expresión postsináptica de j):
1. **vector completo (~3000 genes)** = referencia (el GO ya establecido).
2. **panel de receptores curados** = hipótesis mecanística (familias de receptores de neurotransmisor
   de *C. elegans*: ACh `acr-*`,`unc-29/38/63`,`gar-*`,`deg-3`,`des-2`,`lev-1/8`,`eat-2`;
   GABA `unc-49`,`gab-1`,`exp-1`,`lgc-*`; Glu `glr-*`,`nmr-*`,`avr-*`,`glc-*`,`mgl-*`). Lista exacta =
   intersección con los genes presentes en CeNGEN; se reporta el tamaño del panel.
3. **panel ALEATORIO de igual tamaño** = control (ENSEMBLE de 10, semillas fijas). Responde "¿es por
   ser receptores o por ser N genes cualesquiera?" — misma lógica de nulos del proyecto, aplicada a la
   selección de features.

**Métrica:** AUC del signo (held-out por neurona), por condición. Contraste mecanístico pareado por
semilla: `Δ_mec = AUC(receptores) − media(AUC(aleatorios))`. CI95 bootstrap + t-test.

**Regla de decisión (CONGELADA):**
- **GO mecanístico** ⟺ `receptores > aleatorio` significativo (`Δ_mec > 0`, CI95 excluye 0) →
  **titular mecanístico**: "los receptores postsinápticos predicen el signo".
- **NO-GO mecanístico** ⟺ `receptores ≈ aleatorio` (CI incluye 0) → la señal **no es específica de
  receptores** → **titular molecular-global**: "la identidad molecular global predice el signo, no se
  reduce a receptores conocidos" (sigue siendo positivo e interesante, distinto).
- Se co-reporta cuánto del vector completo capturan los receptores (`AUC(receptores)` vs `AUC(full)`).

**No se reestructura `thesis/` hasta conocer este desenlace** (decide cuál de las dos memorias es).
Script: `scripts/triage_sign_receptors.py` → `data/processed/triage_sign_receptors.json`.

### Adenda 2026-06-23b — CONTROL CORREGIDO (aleatorio NO-receptores) + hallazgo robusto
> Resultado de la primera corrida: receptores(87)=0.621 vs aleatorio(87 de TODOS los genes)=0.597,
> Δ_mec=+0.024, **t-test p=0.061** (zona muerta). **Control mal especificado** (lección ER): el panel
> aleatorio se muestrea de los 13.395 genes, que **incluyen los receptores y genes informativos por
> correlación con tipo celular** → no es un control de "no-receptores". Decisión del director: una
> corrida con el control correcto, regla de parada dura.

**Hallazgo ROBUSTO (independiente de la zona muerta, va al acto 3):** los **87 genes de receptores
igualan al transcriptoma completo** (AUC 0.621 vs 0.607, comparación vs vector completo → sin
ambigüedad). La señal de signo se **concentra en pocos genes interpretables**, no está difusa.

**Control corregido (CONGELADO, una corrida):** receptores(87) vs **panel aleatorio de 87 genes
muestreados SOLO de los NO-receptores** (ensemble 10), misma n=20, mismo split por neurona by_j.
- **GO MECANÍSTICO** ⟺ receptores se separan **limpiamente** (`Δ>0` **y t-test p<0.05**) → titular
  mecanístico, ganado con el control correcto.
- **NO-GO** ⟺ sigue p≈0.06 con el control limpio → **molecular-global es la verdad**; fijar titular y
  reestructurar sin más dudas.
- **REGLA DE PARADA DURA:** UNA corrida. Si no separa, **NO** probar paneles curados / más semillas /
  variantes. El resultado manda en ambas direcciones.

Script: `scripts/triage_sign_receptors_v2.py` → `data/processed/triage_sign_receptors_v2.json`.
