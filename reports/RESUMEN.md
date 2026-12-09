# Informe de entrenamiento — modelo de riesgo de deserción (ECERLAB)
*Estado: 2026-12-09. Revisión independiente final: ver sección 13. Todas las cifras salen de `reports/` y `models/`.*

## 1. Encuadre
Alerta temprana de deserción escolar (abandona o se cambia de colegio, medida en un año) para política pública; predicción en cualquier momento del año (posterior a mitad de año). Unidad: alumno. Acción: marcar al 20 % de mayor riesgo para intervención. Métrica principal: PR-AUC (prevalencia 0,248); además recall/precisión en el top-k, Brier y calibración. Datos chilenos: `gpa` 1–7, `family_income` en CLP. **Supuestos confirmados por el usuario, sin diccionario oficial.**

## 2. Entorno
Python 3.12.10 (`.python-version`), `uv`, 95 paquetes con `==` (`requirements.txt`), semilla 42, Apple M1 Max / 32 GB, dataset 350 KB → sin Docker (el `docker-compose.yaml` fija Python 3.11 y no se usa). MLflow con SQLite (`mlflow.db`).

## 3. Datos y auditoría
4.060 filas → 4.000 únicos (60 copias exactas eliminadas). Nulos: `gpa` 323, `attendance` 330, `study_hours` 341, no informativos (p = 0,26/0,50/0,39). Auditoría de fuga: 0 alertas ALTA/MEDIA; etiqueta barajada AUC 0,500.

## 4. Fuga de datos
Sin colegio ni fecha: **fuga por grupo y temporal no verificables** (declarado). Fuga por sujeto resuelta (duplicados eliminados antes de dividir; ids disjuntos verificados en un test). Variables sospechosas revisadas en `fuga_fase4.txt`; `gpa` es legítima (promedio anual) y se entrega además un modelo sin `gpa`.

## 5. Validación
Holdout de 800 alumnos reservado en el PASO 00 (solo ids) antes de todo análisis, evaluado una vez. Desarrollo: 3.200 alumnos, `RepeatedStratifiedKFold` 5×5 semilla 42. Sin grupos: no hay bootstrap por colegio (IC optimistas).

## 6. Preprocesamiento
Todo dentro del `Pipeline` (`src/preproc.py`): lectura con formato chileno, anulación de valores fuera de rango (máximos de negocio: 40 h, 5,0, 5.000.000 CLP) con aviso, mediana + indicador de nulo, `StandardScaler`. Reglas congeladas en el artefacto + sha256. Prueba de fila cruda aprobada (`pipeline_fase6.txt`, test automático).

## 7. Resultados en desarrollo
PR-AUC fuera de fold (6 variables, LR): 0,4645 (tasa base 0,248; regla `gpa` 0,391; regresión 3 vars 0,457). Algoritmos sin afinar (PR-AUC con `gpa`): LR 0,469 > RF 0,449 > XGBoost 0,431 > LightGBM 0,425 > HistGB 0,408 > árbol 0,348; los árboles/boosting son peores que la LR con IC95 < 0. Afinado anidado: boosting mejora (+0,024/+0,028) pero no alcanza a la LR; la LR afinada **bien hecha** (sin penalizar el intercepto) aporta +0,002 ± 0,004 → `C` = 1. Frente al benchmark de 3 variables, la LR no gana en PR-AUC (+0,013 [−0,004; 0,031]); sí en AUC (+0,025). **Desviación declarada:** la regla estricta de parsimonia daba 3 variables; el usuario mantuvo 6 con el AUC (+0,022 [0,012; 0,032]) como desempate (`docs/eleccion_modelo.md`).

## 8. No supervisado
K-Means: sin estructura natural (silhouette máx. 0,14); no se usa como variable (`no_supervisado_fase8.txt`).

## 9. Interpretación, equidad, calibración y cortes
Variable dominante `gpa` (quitarla cuesta ≈ 0,09 de PR-AUC). Calibrado sin calibrador (pendiente 0,966). Top 20 % (p ≥ 0,3718): precisión 0,49, recall 0,39, lift 1,96 en dev. Las alertas se concentran en los tramos de menor ingreso, con calibración por tramo (sesgo Q1−Q5 −0,012 [−0,058; 0,036]); con beca se marca menos (13 % vs 21 % en holdout).

## 10. Holdout final (una sola vez)
| | PR-AUC | AUC | Brier | Marcados | Precisión | Recall |
|---|---|---|---|---|---|---|
| M1 con `gpa` | 0,534 [0,461; 0,609] | 0,763 | 0,155 | 17,8 % | 0,570 | 0,407 |
| M2 sin `gpa` | 0,425 [0,362; 0,497] | 0,703 | 0,170 | 17,9 % | 0,483 | 0,347 |
Marcando el mismo número de alumnos, M1 supera a la regla `gpa` (IC95 > 0) y **no** se distingue de la regresión de 3 variables. Resultó mejor que en dev (percentil 96–100 de 50 particiones): se espera rendir como en dev (PR-AUC ≈ 0,48). ECE 0,049 (dev 0,015).

## 11. Entregables
Artefactos y fichas en `models/`; 17 tests (`tests/test_modelo.py`) y arnés de roturas (`tests/romper_modelo.py`: 11 roturas, todas detectadas, `roturas_fase13.txt`); monitoreo (`docs/monitoreo.md`, `src/14_monitoreo.py`); `README.md`; bitácora y declaración de elección en `docs/`.

## 12. Limitaciones y trabajo pendiente
Fuga temporal y por grupo no verificables; etiqueta mezcla abandono y cambio de colegio; diccionario no oficial y piso de 100.000 CLP no verificado; datos con indicios de ser sintéticos (|r| ≤ 0,05 entre variables); equidad solo por ingreso y beca; IC por alumnos optimistas; el diccionario inicial se calculó con todos los datos (contaminación de exploración); `activities` sin máximo definido; tablas de LR afinada de las Fases 9–10 originales con defecto de solver (declarado, no rehechas); orden Top-k decidido con EDA de dev; el proyecto no está bajo Git (la skill lo pide); estabilidad de 50 particiones usa todos los datos. No validado frente a colegios nuevos ni con desenlaces futuros.

## 13. Revisión independiente
Fases 6, 9–10: `python-pro` y `ml-engineer` (hallazgos corregidos en la bitácora). Revisión final de la Fase 13: ver `docs/sesion_01_encuadre.md`.
