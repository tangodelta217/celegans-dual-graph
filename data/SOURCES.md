# Manifiesto de fuentes de datos — Fase 1

> Procedencia, versión y licencia de cada dataset.
> `data/raw/` es solo lectura; cada descarga se registra con su hash en DVC.
> Verificación: las URLs y versiones se confirmaron por fetch/API reales (junio 2026).

## Resumen

| Artefacto(s) | Fuente | Versión a fijar | Licencia | Tamaño |
|---|---|---|---|---|
| `A_chem`, `A_gap` | Cook et al. 2019 (WormWiring) | SI 5 *corrected July 2020* | No especificada (citar) | ~4 MB |
| `A_pep_mask` | Ripoll-Sánchez et al. 2023 | GitHub `01022024` (mid-range) | MIT / CC-BY-4.0 | ~0.2 MB |
| `sign_prior` (+ co-exp.) | CeNGEN (Taylor 2021) + NT atlas (Wang/Hobert 2024) | CSV `021821 thr.` + eLife 13:RP95402 | No espec. / CC-BY-4.0 | ~10–40 MB |
| `atlas_trials` | Randi et al. 2023 (DANDI 001075) | `0.240930.1859` | CC-BY-4.0 | decenas de GB (NWB) |
| `spontaneous` | Atanas 2023 / WormID (DANDI 000776) | `draft` (pin por fecha+hash) | CC-BY-4.0 | **~1.01 TB** (38 NWB) |

---

## 1. Conectoma → `A_chem`, `A_gap`

- **Cita:** Cook SJ et al. (2019). *Whole-animal connectomes of both C. elegans sexes.* Nature 571:63–71. DOI 10.1038/s41586-019-1352-7.
- **URL:** https://wormwiring.org/pages/adjacency.html → `SI 5 Connectome adjacency matrices, corrected July 2020.xlsx`
- **Versión:** corregida julio 2020 (correcciones de Rahat sobre la v2). *No* usar la original.
- **Formato:** `.xlsx` (~4 MB). Hojas: `hermaphrodite chemical` (→ `A_chem`, conteo de sinapsis dirigido pre→post), `hermaphrodite gap jn symmetric` (→ `A_gap`, simétrico).
- **Licencia:** no declarada; uso académico con cita obligatoria (no redistribuimos el crudo).
- **Qué extraemos:** matrices dirigida (química) y simétrica (gap); subset a ~180 neuronas de cabeza por nombre de fila/columna.
- **Caveats:** animal completo → sub-seleccionar cabeza; verificar simetría de gap como sanity check; nombres estándar (resolver L/R y clases en el registro).
- **Alternativas:** Witvliet 2021 (nerve ring, validación cruzada); Varshney/White (histórico).

## 2. A_pep → `A_pep_mask` (Ripoll-Sánchez 2023)

- **Cita:** Ripoll-Sánchez L et al. (2023). *The neuropeptidergic connectome of C. elegans.* Neuron 111(22):3570–3589. DOI 10.1016/j.neuron.2023.09.043.
- **URL (recomendada):** GitHub `LidiaRipollSanchez/Neuropeptide-Connectome` → `Adjacency matrices for networks/01022024_neuropeptide_connectome_mid_range_model.csv` (MIT). DOI citable alternativo: Figshare `10.6084/m9.figshare.24187113` (CC-BY-4.0, sello 08062023 — anterior a la corrección de genes `dmsr-5`/`npr-34`).
- **Versión:** archivos `01022024` (corrigen 2 genes). **Modelo recomendado: MID-RANGE** (su compartimento "head" coincide con nuestro dominio; short = cota inferior conservadora, long = cota superior/control de sensibilidad).
- **Formato:** CSV matriz dirigida 302×302 (fila = emisor NPP, col = receptor GPCR), entero = nº de pares NPP–GPCR co-expresados. Orden en `Scripts & data/26012022_num_neuronID.txt`.
- **Qué extraemos:** `A_pep_mask[i,j] = 1 si peso[i,j] > 0`; subset a cabeza. (Opcional: guardar también el peso.)
- **Caveats:** **confirmar orientación fila/col antes de fijar** (no transponer); verificar `shape == (302,302)` tras descargar; umbrales del paper = CeNGEN nivel 4 + EC50 ≤500 nM; **es un prior predicho, no medida funcional.**
- **Nota para el control negativo (Fase 4):** la `A_pep` aleatoria debe preservar grado (degree-preserving rewiring), no Erdős–Rényi, para no inflar la mejora.

## 3. CeNGEN → `sign_prior` (+ base de co-expresión)

- **Cita:** Taylor SR et al. (2021). *Molecular topography of an entire nervous system.* Cell 184:4329–4347. DOI 10.1016/j.cell.2021.06.023. **NT consolidado:** Wang C, … Hobert O (2024). *A neurotransmitter atlas of C. elegans…* eLife 13:RP95402 (CC-BY-4.0).
- **URL:** https://www.cengen.org/downloads/ → `021821_{liberal_threshold1,medium_threshold2,conservative_threshold3,stringent_threshold4}.csv`. Tabla NT: Supplementary de eLife 95402.
- **Versión:** release `021821` (18-feb-2021). No existe un "CeNGEN 2.0" oficial; fijar por fecha + hash.
- **Formato:** CSV gen × clase neuronal (0 / TPM>umbral). `threshold2` >10 MB.
- **Qué extraemos:** `sign_prior` (+1 Glu/ACh, −1 GABA, 0 ambiguo) por neurotransmisor de la fuente — usar la **tabla curada de Wang/Hobert 2024** como principal y CeNGEN como respaldo de expresión. La matriz de expresión sirve además de referencia (la restricción peptidérgica viene de Ripoll-Sánchez, no de aquí).
- **Caveats:** expresión por CLASE (~128), mapear clase→neuronas; **`sign_prior` es un prior** (el signo funcional depende del receptor postsináptico → 0 cuando es ambiguo); el umbral elegido cambia resultados → fijarlo en config y reportar sensibilidad.

## 4. Atlas de propagación → `atlas_trials` (Randi 2023)

- **Cita:** Randi F, Sharma AK, Dvali S, Leifer AM (2023). *Neural signal propagation atlas of C. elegans.* Nature 623:406–414. DOI 10.1038/s41586-023-06683-4.
- **URL:** https://dandiarchive.org/dandiset/001075 (`dandi download DANDI:001075/0.240930.1859`). Código: `github.com/leiferlab/pumpprobe` (GPL-3.0) + `wormneuroatlas`.
- **Versión:** `0.240930.1859` (la más reciente publicada; la inmutable, no "draft").
- **Formato:** NWB (223 archivos, 113 animales), **decenas de GB**. Licencia CC-BY-4.0.
- **Qué extraemos:** por par (i,j): signo, amplitud (⟨ΔF/F₀⟩ ventana 30 s) y latencia (rise time del kernel, 1/e→pico). Cobertura: 23.433 pares (66%), 186/188 neuronas de cabeza.
- **Caveats:** **cobertura parcial (66%)** → los pares no medidos NO son negativos; cuidar el split por pares; alinear convención de fusión de clases (`merge_bilateral`…); FunCoNN (web) solo para inspección, números canónicos desde NWB/`pumpprobe`.

## 5. Espontáneo → `spontaneous` (Atanas 2023 / WormID)

- **Cita:** Atanas AA et al. (2023). *Brain-wide representations of behavior…* Cell 186:4134–4151. DOI 10.1016/j.cell.2023.07.035. **ID:** NeuroPAL (Yemini 2021). **Corpus:** Sprague et al. 2025 (WormID, Cell Rep. Methods).
- **URL:** https://dandiarchive.org/dandiset/000776 (`dandi download DANDI:000776/draft`) + portal https://www.wormwideweb.org. Corpus WormID: dandisets 000715/000541/000714/000692/000565/000472.
- **Versión:** solo `draft` (mutable) → fijar timestamp + hashes; migrar a versión inmutable si DANDI la publica.
- **Formato:** NWB (38 gusanos), **~1.01 TB** (~26 GB/gusano). Licencia CC-BY-4.0 (corpus agregado WormID: CC BY-NC-ND — verificar antes de redistribuir).
- **Qué extraemos:** trazas GCaMP por ROI + identidad NeuroPAL (~143±12 neuronas de cabeza/animal) + comportamiento. Máscara de no-identificadas (NaN), **nunca imputar**.
- **Caveats / estrategia:** es **actividad espontánea, NO el atlas** (no confundir). Por el tamaño (1 TB), se recomienda **streaming remoto selectivo** (fsspec/remfile + pynwb: leer solo trazas + tabla de identidades, sin bajar los volúmenes de imagen) o un **subconjunto de animales**. Per la spec, el espontáneo es para *preentrenar* (la MVP de Fase 2 va con el atlas), así que puede ir después del atlas.

---

## Decisiones (resueltas por el director, 2026-06-19)
- **A_pep: MID-RANGE titular**; construir las **tres** máscaras (short/mid/long) ya en Fase 1
  con la misma tubería; barrido short/mid/long en Fase 4 sobre el subconjunto de cabeza.
- **CeNGEN: threshold 2 (medio)** + reporte de sensibilidad; `sign_prior` desde **Wang/Hobert 2024**.
- **Atlas: objetivo PROCESADO vía `wormneuroatlas` (decisión #4, resuelta).** El paquete
  `wormneuroatlas==0.0.7.3` expone el atlas ya procesado **sin el NWB crudo**:
  `get_signal_propagation_map` (ΔF/F = amplitud), `get_signal_propagation_q` (significancia →
  signo), `get_signal_propagation_occurrence_matrix` (occ1 = máscara de pares medidos) y kernels
  (latencia/escala). En 300 neuronas L/R-separadas, integrado con CeNGEN y Ripoll en el mismo
  espacio de IDs. **head×head: 69% de pares medidos** (coincide con el paper). ⇒ El objetivo
  supervisado del atlas = (signo, amplitud, latencia) por par + máscara medida; **se omite el
  NWB de decenas de GB para la MVP** (el NWB crudo, DANDI 001075 v`0.240930.1859`, queda como
  recurso futuro si se quisieran trazas). *Implicación:* el modelo de observación predice el
  estadístico de respuesta por par, no trazas `[K,T,N]`. Máscara de medición = artefacto de 1ª
  clase; pérdida/métricas SOLO sobre pares medidos; comprobar si los huecos son MAR o estructurados.
  (`get_kernel` del paquete tiene un bug; la latencia se extraerá del dato subyacente o se parchea.)
- **Espontáneo**: streaming selectivo (trazas + identidades), nunca persistir el TB de imagen.
- **Control negativo A_pep (Fase 4):** aleatorización **dirigida** preservando in/out-degree
  (modelo de configuración dirigido o edge-swap dirigido), no Erdős–Rényi ni solo grado total.
- **A_pep orientación:** antes de fijar la máscara, verificar orientación emisor→receptor contra
  un par neuropéptido–receptor conocido de la literatura + assert de `shape==(302,302)`.

## Estado de descarga (2026-06-19) — versionado en DVC

| Archivo | SHA256 (16) | Tamaño |
|---|---|---|
| `connectome/Cook2019_SI5_corrected_July2020.xlsx` | `1f4fdbf84746b69b` | 4.0 MB |
| `peptidergic/ripoll2023_short_range.csv` | `ee630f66dbb78a49` | 181 KB |
| `peptidergic/ripoll2023_mid_range.csv` | `97569885d58d947c` | 181 KB |
| `peptidergic/ripoll2023_long_range.csv` | `57ebc0919860bafc` | 182 KB |
| `peptidergic/ripoll2023_neuronID.txt` | `0f3a73e4f3cda8c9` | 2.9 KB |
| `cengen/cengen_021821_threshold2.csv` | `de03fc03cacdf4c1` | 13 MB |
| `cengen/cengen_021821_threshold4.csv` | `478791be7f43d46e` | 9.6 MB |

Verificación: Ripoll-Sánchez = 302×302 **dirigida (asimétrica)**, aristas short 31417 < mid 40425
< long 53558; orden de neuronas `I1L…VC06`. Cook = 7 hojas (incl. `hermaphrodite chemical`,
`hermaphrodite gap jn symmetric`). CeNGEN = 13669 genes × 128 clases. **Pendiente de descarga:**
atlas Randi (DANDI 001075, decenas de GB) y espontáneo (DANDI 000776, streaming).
