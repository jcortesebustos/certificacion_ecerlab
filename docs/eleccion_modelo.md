# Declaración de elección del modelo (ANTES de evaluar el holdout)

Fecha: 2026-12-09. Esta declaración se escribió **antes** de leer ninguna fila del holdout. Quien valida es el usuario; las decisiones de negocio fueron suyas (marcadas «usuario»).

## Elección
- **Algoritmo:** regresión logística (L2, `C = 1`, sin afinar, sin `class_weight`), dentro de un `Pipeline` de scikit-learn. *Razón:* ningún otro algoritmo (Random Forest, XGBoost, LightGBM, HistGB, árbol), con o sin afinar, la supera: todos son peores en PR-AUC con IC95 < 0 (Fase 10). Afinar `C` bien hecho (sin penalizar el intercepto: `lbfgs`/`saga`) da ΔPR-AUC +0,002 ± 0,004 y Brier 0,1649 vs 0,1646: no aporta nada, por eso `C = 1` (usuario). *Corrección:* la versión inicial de esta frase atribuía un Brier peor (0,181) al afinado; era un artefacto del solver `liblinear`, que penaliza el intercepto.
- **Modelo principal (M1, con `gpa`):** 6 variables: `gpa`, `family_income`, `failed_courses`, `study_hours`, `scholarship`, `attendance` (usuario). Se descartan `activities` y `library_use` (ruido por permutación; ΔPR-AUC del subconjunto vs completo +0,0006, IC95 [−0,006; 0,007]).
- **Modelo de sensibilidad (M2, sin `gpa`):** las mismas sin `gpa`. Se entrega junto al principal por la estrategia aprobada (`gpa` concentra ~0,09 de PR-AUC; momento de medición no verificable).
- **`family_income` se mantiene** en el modelo (usuario): el modelo está calibrado por tramo y mejora la detección de los tramos de menor ingreso; las alertas se concentran en ellos (se declara como advertencia).
- **Reglas de limpieza (usuario):** `study_hours` ≤ 40, `library_use` ≤ 5,0, `family_income` ≤ 5.000.000 CLP (fuera de rango → NaN → mediana). Notas 1–7; coma decimal y punto de miles aceptados en texto.
- **Preprocesamiento:** mediana + indicador de nulo (`gpa`, `attendance`, `study_hours`), `StandardScaler`, todo dentro del Pipeline y ajustado solo con train.
- **Sin calibrador** (Platt −0,00002 ± 0,00015; isotónica peor).

## Desviación declarada: criterio de desempate entre 3 y 6 variables
La regla de parsimonia escrita en la Fase 11 (se queda con un subconjunto si su IC de ΔPR-AUC no queda enteramente < 0 y es más simple) **también la cumple Top-3** (ΔPR-AUC [−0,031; +0,004]). Top-6 − Top-3: PR-AUC +0,014 [−0,002; 0,030], recall@20 % +0,018 [−0,0005; 0,037] (ninguno demostrable) y **AUC +0,022 [0,012; 0,032] (demostrable)**; Brier 0,1646 vs 0,1679. El **usuario decidió mantener 6 variables (2026-12-09), declarando el AUC y la calibración como criterio de desempate** (ventaja demostrable en AUC; el corte top-20 % y la PR-AUC no muestran diferencia demostrable). Esta elección se fijó con conocimiento de los resultados de dev, no a priori: se declara como desviación de la regla estricta. Revisión independiente (`ml-engineer`) respalda que la desviación es explícita y que la regla estricta habría dado 3 variables.

## Corte (usuario: top 20 % recomendado)
Umbral de **probabilidad fijo**, calculado con las predicciones fuera de fold de desarrollo (promedio de 5 repeticiones), no un percentil que se recalcule en el holdout:

| Modelo | Marcar si p ≥ | Marcados en dev | Precisión (dev) | Recall (dev) | Lift (dev) |
|---|---|---|---|---|---|
| M1 con gpa | **0.3718** | 20.0 % | 0.487 | 0.392 | 1.96 |
| M2 sin gpa | **0.3345** | 20.0 % | 0.388 | 0.312 | 1.56 |

## Rendimiento esperado (desarrollo, fuera de fold; calculado por el pipeline)
| Modelo | PR-AUC | AUC | Brier | ECE |
|---|---|---|---|---|
| M1 | 0.4645 | 0.7175 | 0.1646 | 0.0153 |
| M2 | 0.3696 | 0.6550 | 0.1766 | 0.0215 |
Referencias: tasa base PR-AUC 0,248; regla «gpa más bajo» 0,387; regresión de 3 variables 0,451.

## Plan del holdout (se ejecuta UNA vez)
- Se evalúan **los artefactos exactos** `models/modelo_desercion_con_gpa.joblib` y `…sin_gpa.joblib`, con el umbral de la tabla (no se reajusta nada).
- Se reporta precisión y recall con **el umbral de dev** y, aparte, el rendimiento marcando **el mismo número de alumnos** con la regla ingenua (`gpa` más bajo) y con la regresión de 3 variables entrenada en dev. IC95 por bootstrap de 2.000 remuestras de los 800 alumnos del holdout.
- **Estabilidad:** 50 particiones 80/20 repetidas sobre los 4.000 alumnos únicos (usa todos los datos; se declara). Si el resultado del holdout cae fuera de su distribución, **no se reajusta mirando el holdout**: se investiga y se reporta.
- Si el holdout rinde peor, no se cambia el modelo ni el corte.

## Orden de los hechos (trazabilidad)
El repositorio Git se creó después del holdout; la secuencia se respalda con las marcas de tiempo de archivos (`docs/eleccion_modelo.md` 12:41:21; `reports/holdout_resultado.json` 12:44:06; `src/12_holdout_final.py` 12:34:57, con la verificación de hashes de esta declaración antes de leer el holdout) y con el sha256 de `reports/holdout_ids.csv`. Declarado aquí por honestidad: Git no lo prueba.

## Hashes (sha256) — congelados
| Elemento | sha256 |
|---|---|
| `src/preproc.py` | `be5065a3eaa8c9bdea9df02f3867e3279ef46a99900076a14e1b499e1a1e7313` |
| `src/validacion.py` | `5fad47ab8e452691aeb23f5fc9eb6cc189c5fdef738ef19169110141cc818970` |
| `requirements.txt` | `33d59e5c14ff6143ea64b008da26e64b2990d9e1163b3173abef2339fe807c7c` |
| `data/ANEXO_N1_dataset.csv` | `6485b51f39232c1cccf2eac7aae4a10209a11f27d926f681f21d14cb030bbaa6` |
| `data/dev.csv` | `6a2806f879761c31a8fc53a13c168a57fce1d8f3b3ca93a3b221cee7bdce1bbf` |
| `reports/holdout_ids.csv` | `82e8c134011205eb9dd2f7c7dd72912898b4bcb867a41fe60b3f8f4f94ae0b8a` |
| `models/modelo_desercion_con_gpa.joblib` | `fc99243f39e7fa129fee853a6cef149b6f621d0353f929232e74209429d3e4de` |
| `models/modelo_desercion_sin_gpa.joblib` | `11389a0c3a385bc4eab58d89e65349d1057578160f79d60c4414ae2814f906dd` |

## Limitaciones declaradas de antemano
Fuga temporal y por grupo no verificables (no hay fecha ni colegio); etiqueta que mezcla abandono y cambio de colegio; diccionario no oficial (unidades y momento de medición son supuestos); datos con indicios de ser sintéticos; equidad solo por ingreso y beca; el diccionario inicial pegado por el usuario se calculó con todos los datos (contaminación de exploración del holdout, declarada); IC por alumnos optimistas (no hay bootstrap por grupos); `activities` sin máximo definido.
