# Pre-registro — Titular real-vs-random sobre DATO REAL (Fase 3)

> **Congelado el 2026-06-22 ANTES de ejecutar y de mirar resultados** (decisión del director:
> protocolo congelado; TOST como pieza central). Cualquier desviación se documentará como tal.
>
> **Enmienda 2026-06-22 (aún pre-resultados, ningún `.done` generado):** a petición del director se
> añaden (i) el **umbral de potencia** del control positivo anclado al régimen realista, (ii) la
> **tercera lectura** (zona muerta) en la regla de decisión, y (iii) el **δ primario = 0.03**
> (cierre conservador; 0.05 como robustez).

## Hipótesis y contraste
- **H1:** la estructura peptidérgica específica (`A_pep` real) mejora la predicción del atlas frente
  a una `A_pep` aleatoria de **mismo grado dirigido**.
- **H0:** no la mejora (equivalencia dentro de un margen pre-registrado).
- **Contraste principal de H1 = dual(A_pep real) vs dual(A_pep aleatoria, ENSEMBLE).** Por semilla:
  `Δ = amp_corr_sig_wireless(dual_real) − media(ensemble aleatorio)`.
- **anatómico-vs-dual = DESCRIPTIVO** (confundido por capacidad); NO es el test de H1.

## Datos (solo lectura, versionados)
- Atlas objetivo: `data/processed/atlas_target.npz` (`amplitude`, `category`); N=168.
- Conectoma: `A_chem.npy`, `A_gap.npy`, `sign_prior.npy`.
- `A_pep`: **dispersa por peso, densidad 0.04** (`sparsify_by_weight` sobre `A_pep_weight_mid.npy`).
  *Razón pre-registrada:* la `A_pep` `mid` (~57 % de pares) es **degenerada** para la aleatorización
  preservando grado (el barajado ≈ original); la versión dispersa hace el nulo no degenerado.
  *Caveat asumido (revisión):* esto testa el subgrafo de mayor peso, no la capa completa; el barrido
  de densidad queda para Fase 4.

## Modelos (3, pareados, MISMOS splits)
1. **anatómico** — `use_peptidergic=False`.
2. **dual_real** — `A_pep` real dispersa.
3. **dual_random** — **ENSEMBLE de 8** aleatorizaciones `directed_degree_preserving`
   (double-edge swap, 15 swaps/arista; preserva in/out-degree por nodo).

## Protocolo CONGELADO (no se toca tras ver resultados)
- **Semillas:** 20 (seeds 0–19). **Split por pares held-out** (`test_frac=0.2`), fijo por semilla,
  idéntico para los 3 modelos.
- **Hiperparámetros:** `lam_l1=1e-3` (dual; 0 en anatómico), `n_steps=1800`, optimizador AdamW
  (config de `train_dual`), `w_chem` inicializado desde el prior de signo.
- **Métrica primaria (discriminadora):** `amp_corr_sig_wireless` (pares significativos con `A_pep`
  candidato y `A_chem=0`). **Secundarias:** `amp_corr_significant`, `sign_auc` (**nunca** `sign_acc`),
  `inhib_recall`.
- **Regla de exclusión (previa):** semillas cuyo subconjunto wireless de test quede vacío
  (métrica NaN) se excluyen; se **reporta el recuento** de excluidas.
- **Ensemble aleatorio:** generado con semillas `rand_seed0=1000..1007`, ANTES de mirar métricas.

## Estadística
- **t-test de una muestra** (Δ vs 0) + **Wilcoxon** (robustez; potencia baja, no se vende como fuerte).
- **CI bootstrap 95 %** del Δ (percentil, 10 000 remuestreos, semilla bootstrap=12345).
- **TOST (equivalencia)** con margen **SESOI pre-registrado**: **δ = 0.03 = PRIMARIO** (conservador,
  el que **manda** en la regla de decisión y el cierre) y **δ = 0.05 = robustez** (secundario, laxo).
  Equivalencia concluida si `tost_p = max(p_lower, p_upper) < 0.05`. *(El job en marcha calcula TOST
  inline a δ=0.05; el δ=0.03 primario se recomputa del mismo vector `per_seed_real_adv` guardado vía
  `_equivalence_stats` — pre-registrado, no post-hoc.)*

## Regla de decisión (pre-registrada) — TRES lecturas, δ primario = 0.03
1. **H0 mecanístico establecido (cierre):** TOST concluye equivalencia a **δ=0.03** (`tost_p<0.05`)
   **y** t-test n.s. → la estructura específica de `A_pep` es **prácticamente equivalente** a un nulo
   de grado (|efecto| < 0.03). Afirmación positiva, no "ausencia de evidencia".
2. **H1 estructural:** `dual_real > random` (t-test p<0.05 **y** CI95 bootstrap inferior > 0) → el
   titular positivo (improbable dado el diagnóstico model-free, pero sería el resultado).
3. **ZONA MUERTA (lectura honesta, NO "seguir tuneando"):** TOST **no** concluye equivalencia a
   δ=0.03 **y** t-test **no** concluye diferencia (efecto < potencia, pero no demostrablemente < δ).
   Se reporta así: *"efecto < δ probable pero sin potencia para equivalencia estricta a ±0.03;
   reportamos el CI95 y dejamos el límite explícito"*. Se comprueba además δ=0.05 (robustez): si a
   δ=0.05 sí hay equivalencia, se reporta como cierre laxo con la salvedad del margen.

## Prerrequisito de interpretabilidad — UMBRAL DE POTENCIA (fijado antes de ver la curva)
El **control positivo del test** (`scripts/poscontrol.py`, barrido `pep_scale` = 0.0, 0.1, 0.3, 0.6,
1.0, 2.0; `pep_contrib` calibrado ≈ 0.00, 0.03, 0.145, 0.612, 0.961, 0.997) debe mostrar a qué
**escala** el contraste real-vs-random **recupera** la estructura (detección = `t-test p<0.05` **y**
`Δ>0`, equivalente a CI95 inferior > 0).

**Régimen realista (anclaje):** `pep_scale ≤ 0.6` ⇒ `pep_contrib ≲ 0.61`, esto es, péptido
**comparable o más débil** que el canal químico (`chem_scale=0.6` en el generador). Es el límite
superior plausible: que la señalización peptidérgica sea, como mucho, tan fuerte como la sináptica.

**Umbral pre-registrado:**
- **Potencia suficiente en el régimen relevante** ⟺ el test detecta a **`pep_scale ≤ 0.6`**
  (`pep_contrib ≲ 0.61`). Entonces un nulo real es interpretable como **H0 sustantivo**.
- **Test CIEGO al régimen relevante** ⟺ la detección **solo** aparece a **`pep_scale ≥ 1.0`**
  (`pep_contrib ≳ 0.96`, péptido **dominante**). Entonces un nulo real es **intrínsecamente
  ambiguo** (no separa H0 de baja potencia) y el veredicto **revierte a límite de
  identificabilidad** del estadístico — NO se afirma H0 sustantivo.
- **Detección parcial** (aparece en `0.6 < pep_scale < 1.0`): potencia parcial; se reporta la escala
  exacta de detección y el veredicto se matiza explícitamente con ese límite.

Se exige además **monotonía** de `Δ` con `pep_scale` (a más contribución peptidérgica, mayor ventaja
real-vs-random) y `Δ ≈ 0` en el ancla `pep_scale = 0`. La ausencia de monotonía sería señal de un
arnés mal especificado, no de un resultado.

## Enmienda 2026-06-22 (pre-resultados del ER) — DIAGNÓSTICO DE IDENTIFICABILIDAD con nulo Erdős–Rényi
> Congelado ANTES de generar `poscontrol_er.json` (ningún `.done` del ER). Motivo: el control
> positivo con nulo de **grado** (`poscontrol.json`) salió **plano** — no detecta real-vs-random a
> NINGÚN nivel, ni con péptido dominante (`pep_contrib ≈ 0.997`), y **sin monotonía** (solo el ancla
> `pep_scale=0` da `Δ≈0`). Un control positivo plano es, por defecto, **sospechoso de arnés roto**;
> no se puede afirmar "límite de identificabilidad" sobre un test que no detecta el caso extremo sin
> antes descartar el bug. El nulo ER es el **desempate obligatorio**.

**Diseño (reusa toda la infraestructura):** mismo barrido `pep_scale` (0.0–2.0), mismo sintético
sparse (densidad 0.04, N=60), mismo readout `amp_corr_sig_wireless`, mismas semillas (6), mismo
ensemble (5). **Única diferencia:** el nulo es **Erdős–Rényi dirigido de misma densidad**
(`directed_erdos_renyi`), que destruye estructura **y** secuencia de grado (nulo **más débil** que el
de grado). Script: `scripts/poscontrol_er.py` → `data/processed/poscontrol_er.json`.

**Criterio PRE-FIJADO (antes de ver la curva ER):**
- **(A) IDENTIFICABILIDAD probada** ⟺ real-vs-ER es **monótono** y **detecta** (`ttest_p<0.05` **y**
  `Δ>0`) a `pep_scale ≥ 0.6–1.0`. Entonces el arnés **sí** recupera estructura cuando existe, y la
  no-detección contra el nulo de **grado** es **SUSTANTIVA**: el grado ya explica todo lo identificable
  vía amplitud. El veredicto del titular se sostiene como **límite de identificabilidad** (el observable
  de amplitud del atlas está determinado por grado, no por identidad de aristas) — afirmación más fuerte
  que un H0 a secas.
- **(B) ARNÉS MAL ESPECIFICADO** ⟺ real-vs-ER **también** plano a péptido dominante. Entonces hay que
  **depurar el arnés antes de redactar**; el veredicto de Fase 3 queda en suspenso (no se cierra sobre
  una conclusión posiblemente falsa).

Sea cual sea la forma de la curva, ese es el hallazgo; **no se tunea** para forzar (A). Hasta tener el
ER, la lectura "identificabilidad" es **hipótesis, no veredicto**.

## Reproducibilidad
Comando: `TIT_MODE=real TIT_APEP_DENSITY=0.04 TIT_SEEDS=20 TIT_NRAND=8 TIT_NSTEPS=1800
TIT_SESOI=0.05` → `scripts/titular.py`. Salida: `data/processed/titular_real.json`
(incluye `per_seed_real_adv` para recomputar el TOST a δ=0.03). Checkpoint reanudable:
`titular_real_ckpt.json`. Lanzado desacoplado (`scripts/run_detached.ps1`).
