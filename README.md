# Certificación ECERLAB — modelo de riesgo de deserción escolar

Alerta temprana de deserción (abandono o cambio de colegio) para EDUData Solutions / Ministerio de Educación. Datos chilenos: notas 1–7, ingreso familiar en CLP. Lo que se entrega es el **proceso** (auditable, sin fuga de datos), no solo el AUC.

## Reproducir
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # versiones fijadas con ==
.venv/bin/python -I -m unittest discover -s tests -v        # 25 tests: 20 del artefacto (VARIANTE=sin_gpa para el otro modelo) + 5 del script de uso
.venv/bin/python tests/romper_modelo.py                      # roturas a propósito: todas deben ser detectadas
```
Semilla 42 en todo. Cada script crea sus carpetas y funciona desde cualquier directorio. **No reejecutar `src/00_reservar_holdout.py` ni `src/12_holdout_final.py`** (el primero invalida el holdout; el segundo ya aborta porque existe `reports/holdout_resultado.json`).

## Orden de los scripts (`src/`)
| Script | Fase | Qué hace | Evidencia (`reports/`) |
|---|---|---|---|
| `00_reservar_holdout.py` | PASO 00 | Quita 60 copias exactas y reserva 800 alumnos (solo ids) | `holdout_ids.csv`, `paso00.json` |
| `01_eda.py` | 3 | EDA con gráficos y pruebas de hipótesis (solo dev) | `eda_resumen.txt`, `figuras/` |
| `02_fuga_fase4.py` | 4 | Auditoría de fuga | `auditoria_fuga.txt`, `fuga_fase4.txt` |
| `preproc.py`, `validacion.py` | 5–6 | Pipeline (limpieza, imputación, escalado) y esquema CV 5×5 | — |
| `03_pipeline_prueba.py` | 6 | Pruebas del pipeline (fila cruda, formato chileno, etiqueta barajada) | `pipeline_fase6.txt` |
| `04_benchmarks.py` | 7 | Tasa base, regla `gpa`, regresión de 3 variables | `benchmarks_fase7.txt` |
| `05_algoritmos.py`, `06_no_supervisado.py` | 8 | 6 algoritmos, con y sin `gpa`; K-Means | `algoritmos_fase8.txt`, `no_supervisado_fase8.txt` |
| `07_afinado_anidado.py` | 9 | Optuna anidado (MLflow en `mlflow.db`). *Solver corregido tras la revisión; resultados de la LR afinada originales con defecto declarado* | `afinado_fase9.txt` |
| `08_comparacion_estadistica.py` | 10 | Bootstrap pareado con IC95 | `comparacion_fase10.txt` |
| `09_seleccion_caracteristicas.py` | 11 | Selección dentro del pipeline | `seleccion_fase11.txt` |
| `10_calibracion_equidad_umbral.py` | 11 | Calibración, cortes top-k, equidad por ingreso y beca | `calibracion_equidad_fase11.txt` |
| `11_entrenar_final.py` | 13 | Entrena y empaqueta los artefactos finales + ficha | `entrenamiento_final.txt`, `models/` |
| `12_holdout_final.py` | 12 | Holdout, **una sola vez** | `holdout_fase12.txt`, `holdout_resultado.json` |
| `13_anexo2_metricas.py` | — | Métricas del Anexo 2 (dev) | `anexo2_metricas.txt` |
| `14_monitoreo.py` | 13 | Referencia de monitoreo y PSI | `monitoreo_fase13.txt`, `models/referencia_monitoreo.json` |
| `15_afinado_lr_corregido.py` | 13 (revisión) | Afinado de la LR con solver correcto vs `liblinear` | `afinado_lr_corregido_fase9b.txt` |
| `17_predecir.py` | uso | **Predice el riesgo de un CSV de alumnos** (verifica hashes, avisa de valores ilegibles) | — |
| `16_ece_comparable.py` | 13 (revisión) | ECE de dev en submuestras de n = 800 vs holdout | `ece_comparable.txt` |

## Entregables
- `models/modelo_desercion_con_gpa.joblib` (+ `.json`): **modelo principal**, regresión logística (C = 1) con 6 variables. `…sin_gpa…`: variante de sensibilidad (5 variables).
- Cargar: `sys.path.insert(0, "src"); m = joblib.load(...); m.predict_proba(df_crudo)[:, 1]`. Marcar si `p ≥ 0,3718` (principal) o `≥ 0,3345` (sin `gpa`). La ficha trae versiones, métricas, hashes, advertencias y limitaciones.
- `docs/eleccion_modelo.md`: elección declarada **antes** del holdout (incluye la desviación de la regla de parsimonia). `docs/sesion_01_encuadre.md`: bitácora. `docs/anexo2_borrador.md`: borrador del Anexo 2. `reports/RESUMEN.md`: informe.
- `docs/monitoreo.md`: criterios de deriva y recalibración.

## Usar el modelo
```bash
.venv/bin/python src/17_predecir.py alumnos.csv --modelo con_gpa --salida riesgo.csv     # --sep ";" si el CSV viene de Excel chileno
```
Entrada: columnas `gpa, family_income, failed_courses, study_hours, scholarship, attendance` (sin `gpa` con `--modelo sin_gpa`), en formato chileno; se admite una columna `id` y columnas extra. Salida: `id`, `probabilidad_riesgo` y `alerta` (1 si p ≥ umbral de la ficha: 0,3718 con `gpa`, 0,3345 sin él). El script verifica el sha256 del modelo y de `preproc.py`, y avisa de valores fuera de rango, ilegibles e ingresos bajo 100.000 CLP (posible formato EE. UU.).

## Uso y advertencias de producción
- Entregar los valores **en formato chileno** (coma decimal; punto de miles). Formatos como «900,000» (EE. UU.), «85%» o beca «Sí»/booleana se leen como dato faltante **sin aviso** (se imputa mediana/moda).
- Usar `predict_proba` y comparar con el umbral de la ficha; `predict()` usa el umbral 0,5, no el del corte.
- El modelo guardado referencia las funciones de `src/preproc.py` por nombre: **editar `preproc.py` cambia las predicciones**, y lo detecta el test de hash.
- `docker-compose.yaml` (Python 3.11) **no se usa y no instala** `requirements.txt` (numpy/scipy/xgboost fijados exigen ≥ 3.12). Se trabaja con `uv` + Python 3.12.
- `ANEXO N°1 dataset.csv` (raíz) es la copia original intacta; `data/ANEXO_N1_dataset.csv` es idéntica (mismo sha256).

## Limitaciones principales
Sin colegio ni fecha: fuga por grupo y temporal **no verificables**; la etiqueta mezcla abandono y cambio de colegio; sin diccionario oficial; datos con indicios de ser sintéticos; equidad solo por ingreso y beca; IC por alumnos (optimistas). Detalle en `reports/RESUMEN.md`.
