# Sesión 01 — Encuadre y entorno (2026-12-09)

## Estado
- Dataset copiado a `data/ANEXO_N1_dataset.csv` (sha256 `6485b51f…bbaa6`, idéntico al original). Original intacto.
- Entorno: `.venv` con Python 3.12.10, `.python-version` = 3.12, `requirements.txt` fijado con `==` (incluye optuna y mlflow).
- Recursos: Apple M1 Max, 10 núcleos, 32 GB RAM; dataset 350 KB. Decisión: solo venv (Docker descartado).
- Duplicados verificados: 60 ids repetidos, cada uno 2 veces, **idénticos en las 10 columnas** (copias al final del archivo, líneas ~4007–4061).
- **PASO 00 (holdout) NO ejecutado todavía.** Ningún EDA ni modelo hasta reservarlo.

## Definiciones aportadas por el usuario (no verificadas contra diccionario; la fuente no trae más datos)
- `dropout` = el alumno abandona los estudios **o se cambia de colegio** (dos conceptos parecidos mezclados en una sola etiqueta → limitación a declarar).
- `gpa` = promedio anual de todas las asignaturas (escala K-12 1,0–7,0).
- `library_use` = horas de uso de biblioteca (no SÍ/NO).
- `study_hours` = horas de estudio; su aporte es **hipótesis a evaluar** (diferencia entre dropout 1 y 0), solo con datos de desarrollo.
- `scholarship` = beca vigente **antes** de la deserción.
- Todo se mide dentro de **1 año en curso**.

## Pendiente de aprobación del usuario
1. Encuadre de la Fase 0 (incluido el momento de predicción: ver pregunta abierta).
2. Eliminar las 60 copias exactas (conservar la primera aparición) → 4.000 alumnos únicos.
3. Holdout: 20 %, estratificado por `dropout`, sobre alumnos únicos, semilla fija, solo ids.

## Actualización: aprobaciones y PASO 00 ejecutado
- Usuario aprobó: encuadre Fase 0, eliminar 60 copias, holdout 20 % estratificado semilla 42. Momento de predicción: **"en cualquier momento, incluso posterior a mitad de año"** (detectar señales; sin fecha, la fuga temporal queda no verificable).
- Objetivo del enunciado: sistema de análisis predictivo de alertas tempranas de deserción para apoyar políticas públicas (EDUData Solutions / Ministerio de Educación).
- `src/00_reservar_holdout.py` ejecutado UNA vez: 4.000 únicos → dev 3.200 (prev. 24,81 %) / holdout 800 (prev. 24,87 %). `reports/holdout_ids.csv` (solo ids, sha256 82e8c134…0b8a, solo lectura). Metadatos en `reports/paso00.json`. **No reejecutar** (el script aborta si existe el archivo).
- Desde aquí todo análisis usa `data/dev.csv`.

## Fases 2–4 cerradas (2026-12-09)
- **Fase 2** (auditoría): `reports/auditoria_fuga.txt`, 0 alertas ALTA/MEDIA. AUC univariado máx. `gpa` 0,662.
- **Fase 3** (EDA): `src/01_eda.py`, `reports/eda_resumen.txt`, figuras y tablas. 9 decisiones de preprocesamiento aprobadas por el usuario con revisión del ml-engineer; **decisión 4 cambiada: `study_hours` > 60 se deja SIN tocar y se declara** (ΔPR-AUC ≈ 0, dropout 22,2 % en esas filas).
- **Fase 4** (fuga): `src/02_fuga_fase4.py`, `reports/fuga_fase4.txt`, `reports/tablas/ablacion.csv`. Etiqueta barajada con pipeline real: AUC 0,504 (LR) / 0,499 (HGB). Holdout intacto (hashes OK).
  - Usuario: **`gpa` es legítima** (promedio de notas). Estrategia aprobada: **entregar dos modelos, con y sin `gpa`** (sensibilidad). `gpa` concentra ~41 % de la mejora de PR-AUC sobre la prevalencia.
  - Declarados como no verificables: fuga temporal, fuga por grupo, medición tardía de variables (sin fechas), piso de 100.000 en `family_income` (supuesto: piso real; el usuario no respondió explícitamente).
  - Limitación: el diccionario pegado por el usuario se calculó con todos los datos (incluye holdout).
  - Observación: `gpa` y `failed_courses` casi no correlacionan (Spearman −0,043); las variables son casi independientes entre sí (posible dato sintético).

## Fase 5 y 6 (2026-12-09)
- **Fase 5 (validación) aprobada:** solo `dev.csv`; `RepeatedStratifiedKFold` 5×5 semilla 42 (no hay colegio: no se valida frente a colegios nuevos); afinado con CV anidada; métrica principal PR-AUC (prevalencia 0,248); cada modelo con y sin `gpa`; benchmarks (tasa base, ordenar por `gpa`, regresión de 3 variables); holdout una sola vez al final.
- **Fase 6 (pipeline):** `src/preproc.py` + `src/03_pipeline_prueba.py`, evidencia en `reports/pipeline_fase6.txt`. Revisión independiente: `python-pro` (código) y `ml-engineer` (resultado). Correcciones aplicadas tras la revisión:
  - Reglas de limpieza **congeladas dentro del artefacto** (kw_args) + sha256 de `preproc.py` adjunto al pipeline (antes el modelo guardado leía `RANGOS` del archivo en vivo: p cambiaba de 0,096 a 0,265 al editarlo).
  - **`family_income` máximo 10.000.000 CLP** (regla de negocio del usuario). Fuera de rango → NaN con aviso y recuento.
  - **Formato numérico chileno** (usuario): coma decimal, punto = separador de miles (solo `family_income`; en las demás columnas, todas < 1.000, el punto solo puede ser decimal). `bool` se anula.
  - Validación de entrada (DataFrame, columnas únicas, no vacío, columnas requeridas) con mensajes claros.
  - `PASO 00` endurecido: aborta si existe cualquiera de `holdout_ids.csv`, `dev.csv` o `paso00.json`. No se reejecutó; hash del holdout intacto.
  - El AUC 0,661 del split 80/20 semilla 42 es el **mínimo de 100 particiones** (media 0,718, sd 0,020); no es referencia.
- **`log1p` en `study_hours` no se aplica:** asimetría 2,21 < 2,5 (umbral heurístico), ΔPR-AUC −0,0017 ± 0,0057 (LR) y 0 (árboles, invariantes a transformaciones monótonas), y el exceso proviene de 9–17 valores extremos, no de una cola natural. Se declara; no se persigue "normalizar".
- **Pendiente:** máximos plausibles de `library_use` y `activities`; el lineal extrapola a p≈0 dentro del rango permitido (p = 0,0005 con 5 M CLP). Indicadores de nulo: ΔPR-AUC +0,002 ± 0,004 (no aportan; se mantienen por robustez y se declara).
- Docker-compose usa Python 3.11; se trabaja solo con venv 3.12 (declarado).

## Fase 7 — Benchmarks (2026-12-09)
- Fase 6 cerrada por el usuario. Limitaciones declaradas (no resueltas): recorte aprendido de `family_income`, máximos de `library_use`/`activities`, piso de `family_income`.
- `src/validacion.py` = esquema de validación único (25 folds, semilla 42); `src/04_benchmarks.py` → `reports/benchmarks_fase7.txt`, `reports/tablas/benchmarks_*.csv`.
- PR-AUC (media ± sd, 25 folds): tasa base 0,248; regla gpa más bajo 0,391; regla más reprobadas 0,305; regresión 3 vars (gpa, failed_courses, family_income) **0,457**; regresión 2 vars sin gpa **0,360**. Referencia: LR completa 0,469 / sin gpa 0,379 (Fase 4) → el benchmark exigente de 3 variables ya captura casi toda la señal (parsimonia: el modelo completo debe superarlo con IC95 en la Fase 10).

## Fase 7 cerrada y Fase 8 (2026-12-09)
- Usuario fijó **máximos de negocio**: `study_hours` ≤ 40, `library_use` ≤ 5,0, `family_income` ≤ 5.000.000 CLP (reemplaza el tope de 10 M y la decisión 4 original: ahora los `study_hours` > 40 se anulan, 17 filas en dev). Efecto medido: PR-AUC lineal 0,4688 (antes 0,4691), árboles 0,408 (antes 0,409): nulo. Pruebas de la Fase 6 repetidas y OK. Pendiente: máximo de `activities`.
- Matiz abierto: un valor sobre el máximo se anula y se imputa con la mediana (ingreso 5.000.001 → trato de familia mediana, p 0,0005 → 0,05 en el lineal). Alternativa: recortar al máximo en vez de anular.
- Fase 8 supervisado (`src/05_algoritmos.py`, `reports/algoritmos_fase8.txt`, sin afinar): PR-AUC con gpa — **LR 0,469**, RF 0,449, XGB 0,431, LGBM 0,425, HistGB 0,408, árbol prof. 3 0,348; sin gpa — LR 0,380, RF 0,361, XGB 0,342, LGBM 0,339, HistGB 0,323, árbol 0,311. LR mejor que todos en ≥ 80 % de los folds. Boosting/RF sobreajustan (PR-AUC train 0,71–0,99 vs val 0,41–0,45); el logloss de validación de XGB/LGBM es mínimo en la iteración ~33–41 de 600.
- Fase 8 no supervisado (`src/06_no_supervisado.py`): silhouette máx 0,14 (k=6) < 0,25, ARI entre semillas 0,49 → **no hay grupos naturales**; AUC del segmento como predictor 0,617 ± 0,019 (< LR 0,721).

## Fase 8 cerrada y Fase 9 — Afinado anidado (2026-12-09)
- `src/07_afinado_anidado.py` → `reports/afinado_fase9.txt`, `reports/tablas/afinado_*.{csv,json}`, `reports/oof/fase9_oof.npz`. Externo = folds 0–4 (mismos que benchmarks/Fase 8), interno 3 folds, Optuna TPE 30 pruebas + MedianPruner, semilla 42. Reproducible (2 corridas idénticas). MLflow en `mlflow.db` (SQLite; el backend de archivos `./mlruns` está en mantenimiento en MLflow 3.18).
- PR-AUC externo afinado (con gpa): **LR 0,471 ± 0,033**, XGB 0,450, LGBM 0,450, RF 0,438; (sin gpa): LR 0,378, XGB 0,363, RF 0,360, LGBM 0,359. Optimismo interno−externo ≈ 0 (−0,002 a +0,007): la búsqueda no sobreajusta. Ganancia del afinado: LR +0,005, XGB/LGBM +0,024/+0,028, RF −0,011 (todas dentro del ruido salvo discusión formal en Fase 10).
- **Hallazgo:** al optimizar PR-AUC la LR elige C muy pequeña (2e-4 a 0,17; piso del espacio = 1e-4) → coeficientes encogidos: PR-AUC casi igual (+0,005) pero **Brier empeora 0,165 → 0,181** (con gpa) y 0,177 → 0,185 (sin gpa). Un criterio de ranking no cuida la calibración. XGB/LGBM eligen árboles muy someros (max_depth 1–2, num_leaves 2–4): señal casi aditiva/lineal.
- Estabilidad de hiperparámetros: LR inestable (CV de C = 2,0), boosting moderada (CV 0,15–1,4).

## Fase 9 cerrada y Fase 10 — Comparación estadística (2026-12-09)
- Usuario aprobó: cerrar Fase 9; **candidato = regresión logística con C=1 (sin afinar)** por calibración (Brier 0,165 vs 0,181 afinada).
- `src/08_comparacion_estadistica.py` → `reports/comparacion_fase10.txt`, `reports/tablas/comparacion_bootstrap.csv`. Bootstrap pareado de 2.000 remuestras de alumnos sobre predicciones fuera de fold agrupadas (n=3.200; 5 repeticiones; afinados 1 repetición). IC95 y Bonferroni (22 comparaciones). **Cluster bootstrap por grupos no posible (no hay colegio).** El IC refleja solo la variabilidad del conjunto de prueba, no la del reentrenamiento (optimista).
- PR-AUC agrupada: LR con gpa 0,464; benchmark B4 (3 vars) 0,451; B2 (regla gpa) 0,387; tasa base 0,248. Sin gpa: LR 0,372; B5 0,353.
- **LR − B4 (con gpa): PR-AUC +0,013 [−0,004; 0,031] → sin diferencia demostrable** (regla: gana el más simple); AUC +0,025 [0,015; 0,037] mejor (también con Bonferroni); Recall@20 % +0,021 [0,001; 0,040]. **LR − B5 (sin gpa): PR-AUC +0,019 [0,002; 0,038]** (no sobrevive Bonferroni).
- LR − B2 (regla ingenua gpa): +0,077 [0,050; 0,104] mejor. Todo modelo > tasa base. Quitar gpa: −0,092 [−0,116; −0,064].
- RF, XGB, LGBM, HistGB y árbol vs LR (con y sin gpa, sin afinar y afinados): **todos PEOR en PR-AUC (IC95 < 0)**; afinados cierran la brecha en Recall@20 % (sin diferencia demostrable).
- Artefacto declarado: la LR afinada (Fase 9) aparece peor al agrupar predicciones (AUC 0,673 vs 0,721 por fold) porque cada fold eligió una C muy distinta (2e-4 a 0,17) y sus escalas no son comparables al juntarlas; no es evidencia contra la LR afinada por fold.
- **Elección: familia = regresión logística C=1. El subconjunto de variables (completo vs 3 vars vs RFECV/permutación) se decide en la Fase 11**, antes del holdout.

## Fase 10 cerrada y Fase 11 — Selección, calibración, equidad, umbral (2026-12-09)
- Usuario: cerrar Fase 10 (familia = LR C=1). No hay atributos sensibles (género, colegio): equidad por **tramos de ingreso** (quintiles de dev: Q1 100.000–557.526 … Q5 1.233.800–2.302.348 CLP) y por beca.
- `src/09_seleccion_caracteristicas.py` → `reports/seleccion_fase11.txt`. Selección dentro del pipeline y por fold. Resultado: Completo(8) PR-AUC 0,4638 / AUC 0,7201. **Top-6 (gpa, family_income, failed_courses, study_hours, scholarship, attendance): PR-AUC 0,4645, ΔPR +0,0006 [−0,006; 0,007], ΔAUC IC [−0,006; 0,001] → sin diferencia con 2 variables menos.** Top-5/4/3 pierden AUC de forma demostrable (Top-3: ΔAUC [−0,036; −0,014]). RFECV(LR) empeora demostrable en PR-AUC (−0,004 [−0,008; −0,001]). Permutación: `activities` (ΔPR 0,0002; barajarla mejora en 36 % de los folds) y `library_use` (0,0035; 32 %) son ruido. Rankings concordantes entre técnicas (Spearman 0,74–0,98). Signos de coeficientes estables en 25 folds (gpa −0,63, ingreso −0,40, beca −0,34, reprobadas +0,33, horas −0,31, asistencia −0,17). Orden Top-k decidido con EDA/ablación de dev: levemente optimista (declarado).
- `src/10_calibracion_equidad_umbral.py` → `reports/calibracion_equidad_fase11.txt`, figuras 10–11, tablas.
  - **Calibración M1 (6 vars)**: pendiente 0,966, intercepto −0,034, ECE 0,038, Brier 0,1646 (tasa base 0,1866). Platt (−0,00002 ± 0,00015) e isotónica (+0,001, peor) no mejoran → **sin calibrador**.
  - **Cortes M1 (por 1.000 alumnos)**: top 10 % → 100 marcados, 56 desertan (precisión 0,56, recall 0,22, umbral p ≥ 0,463); top 20 % → 200 marcados, 98 desertan (0,49; recall 0,39; p ≥ 0,372); top 30 % → 300 marcados, 133 desertan (0,44; recall 0,54; p ≥ 0,310). Benchmark B2 (gpa más bajo): precisión 0,46 / 0,38 / 0,37 y recall 0,19 / 0,31 / 0,45 en los mismos cortes.
  - **Equidad (top 20 %)**: el modelo marca 38 % de Q1 vs 6 % de Q5 (recall 0,55 vs 0,20; FPR 0,29 vs 0,03; brechas demostrables) pero está **calibrado por tramo** (sesgo de calibración Q1−Q5 −0,012 [−0,058; 0,036]). Sin ingreso (M3): marcados parejos (19–21 %) pero subestima Q1 en 0,12 (0,245 pred vs 0,361 real), recall de Q1 cae 0,55 → 0,31, y PR-AUC baja 0,4645 → 0,4353. Beca: con beca marcados 11 % / recall 0,23; sin beca 25 % / 0,46. Ingreso casi no correlaciona con las otras variables (|ρ| ≤ 0,04): no hay sustitutas.
  - Sin gpa (M2, 5 vars): PR-AUC 0,370, AUC 0,655; calibrado (pend. 0,943); top 20 %: precisión 0,39, recall 0,31.
- **Pendiente de decisión del usuario**: subconjunto (Top-6), tratamiento del ingreso, corte top-k según capacidad de intervención.

## Fase 11 cerrada; elección declarada ANTES del holdout (2026-12-09)
- Usuario aprobó: **6 variables** (gpa, family_income, failed_courses, study_hours, scholarship, attendance), **ingreso se mantiene**, **corte top 20 %** (umbral de probabilidad fijo: M1 p ≥ 0,3718; M2 p ≥ 0,3345).
- `preproc.construir_final()` agregado: el artefacto entregable exige SOLO las columnas del modelo; equivalencia numérica con el pipeline evaluado en CV: max|Δp| ≈ 4e-16.
- `src/11_entrenar_final.py` → `models/modelo_desercion_{con_gpa,sin_gpa}.joblib` + fichas `.json` (métricas calculadas por el pipeline, hashes, versiones, advertencias, limitaciones). `docs/eleccion_modelo.md` = declaración previa al holdout.
- `src/12_holdout_final.py` escrito pero **NO ejecutado**: espera el visto bueno del usuario (evaluación única e irreversible). Seguro: aborta si existe `reports/holdout_resultado.json` o si algún hash difiere de la ficha.

## Revisión independiente de Fases 9–10 (ml-engineer, Opus) y decisión del usuario (2026-12-09)
- **Defecto confirmado:** `liblinear` penaliza el intercepto → con `C` pequeño la LR afinada de la Fase 9 predecía p media 0,334 (real 0,248), Brier 0,181 (fold 0: 0,228). Mi explicación anterior («C pequeño aplasta hacia la tasa base») era incorrecta; las probabilidades se aplastan hacia ≈0,5. Con `lbfgs`/`saga`: p media 0,249, Brier 0,169, PR-AUC igual (0,468). Esto afecta: línea «afinar +0,005», la fila LRaf (−0,035) de `afinado_fase9.txt` y `comparacion_fase10.txt`, y la explicación del AUC agrupado (parcial: el intercepto explica ≈0,017 de la caída). **Esas tablas NO se rehicieron; se declaran con este defecto.** `07_afinado_anidado.py` ya usa el solver correcto (no reejecutado). Afinado correcto (scratchpad del agente): ΔPR-AUC vs `C`=1 +0,002 ± 0,004 → `C` = 1 se mantiene por equivalencia, no por calibración.
- **Parcial:** «LR ≻ benchmark de 3 vars» no se sostiene en PR-AUC (+0,013 [−0,004; 0,031]); sí en AUC (+0,025). «RF peor que el benchmark» no es robusto (−0,008 [−0,026; 0,011] con 25 folds). La familia (regresión logística; árboles/boosting peores que ella) se sostiene.
- **Desviación:** mi elección de 6 variables usó el AUC sin declararlo como criterio; la regla estricta daba 3. **Usuario: «mantener las 6»**, con el AUC/calibración como desempate declarado (ver `docs/eleccion_modelo.md`).
- Riesgo declarado: IC optimistas (sin bootstrap por colegio; folds repetidos no independientes).
- Artefactos de `models/` y hashes **sin cambios**. Holdout sin evaluar; espera visto bueno.

## Fase 12 — HOLDOUT evaluado UNA vez (2026-12-09, con visto bueno del usuario)
Evidencia: `reports/holdout_fase12.txt`, `reports/holdout_resultado.json` (solo lectura). Artefactos y umbrales sin tocar; hashes verificados antes de leer el holdout.
- **M1 con gpa (p ≥ 0,3718):** PR-AUC 0,534 [0,461; 0,609] (dev 0,465), AUC 0,763 (dev 0,718), Brier 0,155, ECE 0,049. Marca 142/800 (17,8 %): precisión 0,570, recall 0,407, lift 2,29. Mismo k: regla gpa 0,423/0,302 (M1 mejor, IC > 0); regresión 3 vars 0,521/0,372 (sin diferencia demostrable, IC roza 0).
- **M2 sin gpa (p ≥ 0,3345):** PR-AUC 0,425 (dev 0,370), AUC 0,703, marca 17,9 %: precisión 0,483, recall 0,347. Sin diferencia demostrable frente a los benchmarks.
- **Lectura:** el holdout salió MEJOR que dev, en el percentil 96–100 de las 50 particiones repetidas (ninguna métrica fuera de rango): es una partición favorable, no evidencia de que el modelo rinda más. Expectativa realista: la de dev/estabilidad (PR-AUC ≈ 0,48; precisión ≈ 0,49; recall ≈ 0,41). Las 50 particiones usan todos los datos (incluye holdout; declarado). ECE 0,049 > dev (0,015): calibración algo peor.
- **Equidad (M1):** Q1 marcado 41 % (recall 0,61, FPR 0,28) vs Q5 4,5 % (recall 0,125); con beca marcado 13 % vs sin beca 21 %. Sin ingreso/beca no se juzga causalidad.
- No se reajusta nada tras ver el holdout.

## Fase 13 (2026-12-09): empaquetado, tests y documentación
- `tests/test_modelo.py` (17 tests en ese momento; **corrección posterior: con `sin_gpa` fallaba `test_artefacto_es_reproducible_desde_el_codigo` por un piso fijo de PR-AUC 0,40 y esta frase «ambas variantes pasan» era falsa; arreglado**) y `tests/romper_modelo.py` (11 roturas detectadas; hallazgo propio: los tests de métricas con `clone` no evaluaban el artefacto → se añadió `test_artefacto_es_reproducible_desde_el_codigo`). `C=1e6` solo lo detecta el test de hiperparámetros (límite declarado).
- `src/14_monitoreo.py` + `docs/monitoreo.md` + `models/referencia_monitoreo.json` (PSI: mitades de dev ≤ 0,005; desplazamientos sintéticos > 0,22).
- `README.md`, `reports/RESUMEN.md`. Pendiente: revisión independiente final y decisión sobre Git.

## Revisión independiente final (data-scientist, Opus) y correcciones (2026-12-09)
Confirmado A1 (sin fuga: umbrales y benchmarks salen solo de dev) y A2 (equivalencia 4e-16; hashes). Parcial/refutado y corregido:
- **Suite con `sin_gpa` fallaba** (piso fijo 0,40 vs PR-AUC en dev 0,378) → piso relativo a la ficha; el arnés ahora prueba ambas variantes.
- **+0,002 del afinado corregido sin evidencia en el proyecto** → `src/15_afinado_lr_corregido.py`: ΔPR-AUC +0,0021 ± 0,0043 (3/5), Brier 0,1649 vs 0,1646; `liblinear` reproduce el defecto (Brier 0,181).
- **Equidad/calibración del holdout** más optimista que los datos (Q2 −0,083; Q3–Q5 sobreestimados): RESUMEN y fichas corregidos.
- **ECE no comparable** (n distinto): `src/16_ece_comparable.py`: holdout 0,0488 ≈ p95 de dev con n=800 (0,0487).
- **Roturas no detectadas** (reglas de rango de gpa/attendance/failed_courses dentro del artefacto, moda de beca, ficha sin hash, ficha casi tautológica) → tests nuevos, `models/SHA256SUMS`, 19 tests; el arnés detecta 21/20 roturas.
- **Etiqueta barajada:** dos corridas con el pipeline real dan 0,504/0,499 (`fuga_fase4.txt`, LR/HGB) y 0,505/0,498 (`pipeline_fase6.txt`, lineal/árboles); ambas ≈ 0,50. Cada cifra se cita con su fuente (en `docs/anexo2_borrador.md` había citado la de Fase 6 con números de la Fase 4; corregido). El 0,500 del auditor es solo un control de sanidad del auditor.
- **Entrada ilegible imputada en silencio** («Sí», «85%»): no se cambia `preproc.py` (invalidaría hashes y artefactos); se declara como limitación.
- «Percentil 96–100» reformulado: PR-AUC/AUC p96–98; precisión p100 por marcar menos; recall mediano.

## Segunda revisión independiente (ml-engineer, Opus) y correcciones (2026-12-09)
Confirmado y corregido: (1) reejecutar `11_entrenar_final.py` regeneraba las fichas con la afirmación refutada «calibrado por tramo» y dejaba un test en rojo → `11` ahora escribe advertencias, limitaciones, errata y `SHA256SUMS`, preserva `creado_utc`/commit y es idempotente (verificado: segunda ejecución idéntica); (2) la ficha no se contrastaba con el modelo → `test_ficha_coincide_con_el_modelo` (coeficientes, intercepto, versiones, umbral, precisión/recall, PR-AUC) y 7 roturas de ficha con hash recalculado; (3) tests con `clone` y sin `max_iter/tol/solver/sha256_preproc_` → ahora se compara con `preproc.construir_final` y sus parámetros; (4) RESUMEN: «no está bajo Git» era falso, ECE de dev citado de una sola repetición (0,0176 vs 0,0153 de la ficha; el holdout supera el p95 en 4 de 5), atribución de +0,013/AUC +0,025 a la LR de 8 variables (para 6: +0,014 y +0,022); (5) monitoreo: JSON con `Infinity`, PSI sin leer texto chileno, falta de n mínimo (≥ 500) y piso 0,40 fijado después del holdout → declarado.
No corregido a propósito: entrada ilegible imputada en silencio (formato EE. UU., bool, «85%») → exigiría cambiar `preproc.py` y por tanto el artefacto evaluado; declarado en README, ficha y RESUMEN. `docker-compose.yaml` no instala las dependencias: declarado. El orden elección→holdout solo lo prueban marcas de tiempo (Git se creó después): declarado.

## Script de uso del modelo (2026-12-09)
`src/17_predecir.py` + `tests/test_uso.py` (5 tests): predice desde un CSV, verifica sha256 del modelo y de `preproc.py`, lee formato chileno (`--sep ";"`) y avisa de valores fuera de rango, ilegibles e ingresos bajo 100.000 CLP. Hallazgo al probarlo: «900,000» (formato EE. UU.) SÍ se lee como 900 CLP (no es «ilegible»), por eso el aviso por piso de ingreso. No toca `preproc.py` ni los artefactos. El arnés de roturas ejecuta solo `test_modelo.py`.
