# Informe de entrenamiento — modelo de riesgo de deserción (ECERLAB)
*Estado: 2026-12-09. Revisión independiente final: ver sección 13. Todas las cifras salen de `reports/` y `models/`.*

## 1. Encuadre
Alerta temprana de deserción escolar (abandona o se cambia de colegio, medida en un año) para política pública; predicción en cualquier momento del año (posterior a mitad de año). Unidad: alumno. Acción: marcar al 20 % de mayor riesgo para intervención. Métrica principal: PR-AUC (prevalencia 0,248); además recall/precisión en el top-k, Brier y calibración. Datos chilenos: `gpa` 1–7, `family_income` en CLP. **Supuestos confirmados por el usuario, sin diccionario oficial.**

## 2. Entorno
Python 3.12.10 (`.python-version`), `uv`, 95 paquetes con `==` (`requirements.txt`), semilla 42, Apple M1 Max / 32 GB, dataset 350 KB → sin Docker (el `docker-compose.yaml` fija Python 3.11 y no se usa). MLflow con SQLite (`mlflow.db`).

## 3. Datos y auditoría
4.060 filas → 4.000 únicos (60 copias exactas eliminadas). Nulos: `gpa` 323, `attendance` 330, `study_hours` 341, no informativos (p = 0,26/0,50/0,39). Auditoría de fuga: 0 alertas ALTA/MEDIA. Etiqueta barajada con el **pipeline real** (20 permutaciones): AUC 0,504 (LR) / 0,499 (HGB) en `fuga_fase4.txt` y 0,505 (lineal) / 0,498 (árboles) en `pipeline_fase6.txt`; el control del auditor (0,500) no prueba el pipeline.

## 4. Fuga de datos
Sin colegio ni fecha: **fuga por grupo y temporal no verificables** (declarado). Fuga por sujeto resuelta (duplicados eliminados antes de dividir; ids disjuntos verificados en un test). Variables sospechosas revisadas en `fuga_fase4.txt`; `gpa` es legítima (promedio anual) y se entrega además un modelo sin `gpa`.

## 5. Validación
Holdout de 800 alumnos reservado en el PASO 00 (solo ids) antes de todo análisis, evaluado una vez. Desarrollo: 3.200 alumnos, `RepeatedStratifiedKFold` 5×5 semilla 42. Sin grupos: no hay bootstrap por colegio (IC optimistas).

## 6. Preprocesamiento
Todo dentro del `Pipeline` (`src/preproc.py`): lectura con formato chileno, anulación de valores fuera de rango (máximos de negocio: 40 h, 5,0, 5.000.000 CLP) con aviso, mediana + indicador de nulo, `StandardScaler`. Reglas congeladas en el artefacto + sha256. Prueba de fila cruda aprobada (`pipeline_fase6.txt`, test automático).

## 7. Resultados en desarrollo
PR-AUC fuera de fold, **agrupando las 5 repeticiones** (6 variables, LR): 0,4645; tasa base 0,248; regla `gpa` 0,387; regresión de 3 variables 0,451 (como medias por fold: 0,391 y 0,457; margen real de la LR frente a la de 3 variables: +0,013, no +0,0075). Algoritmos sin afinar (**8 variables**, media por fold; PR-AUC con `gpa`): LR 0,469 > RF 0,449 > XGBoost 0,431 > LightGBM 0,425 > HistGB 0,408 > árbol 0,348; los árboles/boosting son peores que la LR con IC95 < 0. Afinado anidado: boosting mejora (+0,024/+0,028) pero no alcanza a la LR; la LR afinada **bien hecha** (sin penalizar el intercepto) aporta ΔPR-AUC +0,0021 ± 0,0043 (3/5 folds) y Brier 0,1649 vs 0,1646 → `C` = 1 (evidencia: `reports/afinado_lr_corregido_fase9b.txt`, `src/15_afinado_lr_corregido.py`; con `liblinear` el defecto se reproduce: Brier 0,181). Frente al benchmark de 3 variables, la LR de **8 variables** no gana en PR-AUC (+0,013 [−0,004; 0,031]); sí en AUC (+0,025) (`comparacion_fase10.txt`). Para el modelo elegido de 6 variables: PR-AUC +0,014 [−0,002; 0,030] y AUC +0,022 (`seleccion_fase11.txt`). **Desviación declarada:** la regla estricta de parsimonia daba 3 variables; el usuario mantuvo 6 con el AUC (+0,022 [0,012; 0,032]) como desempate (`docs/eleccion_modelo.md`).

## 8. No supervisado
K-Means: sin estructura natural (silhouette máx. 0,14); no se usa como variable (`no_supervisado_fase8.txt`).

## 9. Interpretación, equidad, calibración y cortes
Variable dominante `gpa` (quitarla cuesta ≈ 0,09 de PR-AUC). Calibrado sin calibrador (pendiente 0,966). Top 20 % (p ≥ 0,3718): precisión 0,49, recall 0,39, lift 1,96 en dev. En **desarrollo** el sesgo de calibración Q1−Q5 es −0,012 [−0,058; 0,036]. En el **holdout** la calibración por tramo NO se sostiene del todo: Q2 real 0,347 vs predicha 0,264 (−0,083), Q1 0,381 vs 0,347, y Q3–Q5 quedan sobreestimados (sesgo Q1−Q5 ≈ −0,05, sin IC). Las alertas se concentran en los tramos de menor ingreso: marcados Q1 41 % vs Q5 4,5 % y recall 0,61 vs 0,125; con beca 13 % marcados y recall 0,27 vs sin beca 21 % y 0,48. M2 (sin `gpa`) es más desigual: marcados Q1 51 % vs Q5 2,5 %.

## 10. Holdout final (una sola vez)
| | PR-AUC | AUC | Brier | Marcados | Precisión | Recall |
|---|---|---|---|---|---|---|
| M1 con `gpa` | 0,534 [0,461; 0,609] | 0,763 | 0,155 | 17,8 % | 0,570 | 0,407 |
| M2 sin `gpa` | 0,425 [0,362; 0,497] | 0,703 | 0,170 | 17,9 % | 0,483 | 0,347 |
Marcando el mismo número de alumnos, M1 supera a la regla `gpa` (IC95 > 0) y **no** se distingue de la regresión de 3 variables. Resultó mejor que en dev: PR-AUC y AUC en los percentiles 96–98 de 50 particiones (diferencia 0,069 ≈ 2 errores estándar; EE de PR-AUC con n = 800 ≈ 0,03–0,04); la precisión (percentil 100) es en parte mecánica porque marcó menos (17,8 %, mínimo de las 50), y el recall cae en el percentil 46 (mediano). Se espera rendir como en dev (PR-AUC ≈ 0,48). ECE 0,049: el ECE de dev (0,0153, media de 5 repeticiones, n = 3.200) no es comparable; en submuestras de n = 800 de dev da media 0,034 y p95 0,048. El holdout supera ese p95 en 4 de 5 repeticiones para M1 (P entre 0,029 y 0,064) y en 0 de 5 para M2: M1 queda **algo peor calibrado** que en dev, en el límite de lo esperable por azar (`reports/ece_comparable.txt`). Matices: M2 **no** supera a la regla `gpa` (IC95 de la diferencia en precisión [−0,039; +0,161]) y el IC de M1 frente a la regresión de 3 variables toca exactamente 0,000.

## 11. Entregables
Artefactos y fichas en `models/`; 25 tests (20 en `tests/test_modelo.py`, ambas variantes con `VARIANTE=sin_gpa`, y 5 en `tests/test_uso.py` para el script de uso `src/17_predecir.py`) y arnés de roturas (`tests/romper_modelo.py`:       28 roturas con `con_gpa` y       27 con `sin_gpa`, incluidas reglas de rango alteradas dentro del artefacto, moda de beca y fichas falsificadas **aun con su hash recalculado**; todas detectadas, `roturas_fase13.txt`); `src/11_entrenar_final.py` genera los `.joblib`, las fichas y `models/SHA256SUMS`, y reejecutarlo es idempotente (verificado); monitoreo (`docs/monitoreo.md`, `src/14_monitoreo.py`); `README.md`; bitácora y declaración de elección en `docs/`.

## 12. Limitaciones y trabajo pendiente
Fuga temporal y por grupo no verificables; etiqueta mezcla abandono y cambio de colegio; diccionario no oficial y piso de 100.000 CLP no verificado; datos con indicios de ser sintéticos (|r| ≤ 0,05 entre variables); equidad solo por ingreso y beca; IC por alumnos optimistas; el diccionario inicial se calculó con todos los datos (contaminación de exploración); `activities` sin máximo definido; tablas de LR afinada de las Fases 9–10 originales con defecto de solver (declarado, no rehechas); orden Top-k decidido con EDA de dev; el repositorio Git se creó **después** del holdout (primer commit 12:51): el orden «elección antes del holdout» solo se respalda con las marcas de tiempo (`docs/eleccion_modelo.md` 12:41:21, `holdout_resultado.json` 12:44:06) y el hash de los ids, no con el historial de Git; estabilidad de 50 particiones usa todos los datos. No validado frente a colegios nuevos ni con desenlaces futuros. **Texto ilegible se imputa en silencio** (p. ej. beca «Sí» o booleana, asistencia «85%» → dato faltante; ingreso en formato EE. UU. «900,000» se lee como 900 CLP y la probabilidad pasa de 0,233 a 0,432; el aviso solo cuenta valores fuera de rango). No se corrige en `preproc.py` porque cambiaría el artefacto evaluado en el holdout; la entrada debe venir en formato chileno. Los tests no detectan imputar con media en vez de mediana (efecto medido ≤ 0,001 en p; 0–3 alumnos cambian de marca). «Datos sintéticos» es una sospecha por la independencia entre variables, no un hecho.

## 13. Revisión independiente
Fases 6, 9–10: `python-pro` y `ml-engineer` (hallazgos corregidos en la bitácora). Revisión final de la Fase 13 (`data-scientist`, Opus): encontró y se corrigieron (a) la suite fallaba con `sin_gpa` (umbral fijo de PR-AUC), (b) evidencia del afinado corregido solo existía fuera del proyecto, (c) lectura de equidad/calibración del holdout demasiado optimista, (d) roturas no detectadas (reglas de rango, ficha sin hash, moda de beca), (e) cifras mezcladas (agrupado vs por fold) y la fuente de la cifra de etiqueta barajada (dos corridas, ≈ 0,50). Ver `docs/sesion_01_encuadre.md`.
