# Anexo N° 2 — BORRADOR (no es el documento final)

> Borrador de trabajo (actualizado tras las dos revisiones independientes y el holdout) para conversar con el usuario. **No se ha llenado el .docx.** Todas las cifras salen de archivos del proyecto (`reports/`, `models/`, `docs/`); lo marcado **[PENDIENTE]** depende de una verificación en curso.
> Candidato: ____________  Fecha: 2026-12-09 · Escenario: EDUData Solutions / Ministerio de Educación — alerta temprana de deserción escolar (datos chilenos: notas 1–7, ingreso en CLP).

---
## 1. Requirements.txt
**Entorno aislado y replicable:** Python **3.12.10** (`.python-version` = 3.12), entorno virtual con `uv` (`uv venv --python 3.12 .venv`; `uv pip install ...`), versiones fijadas con `==` (el archivo completo, `requirements.txt`, congela 95 paquetes con sus dependencias). Semillas fijas (42) en todos los pasos.

```text
joblib==1.6.0
lightgbm==4.7.0
matplotlib==3.11.2
mlflow==3.18.1
numpy==2.5.5
optuna==5.1.0
pandas==3.1.2
scikit-learn==1.9.1
scipy==1.18.1
seaborn==0.13.2
xgboost==3.4.1
```
**Recursos medidos:** Apple M1 Max (10 núcleos), 32 GB de RAM, dataset de 350 KB (≈ 0,001 % de la RAM) → Pandas basta; **Docker descartado** (el `docker-compose.yaml` fija Python 3.11 y no aporta a este tamaño). No hay dependencias de sistema salvo `libomp` (ya instalada) para XGBoost/LightGBM. El Anexo 3 queda fuera (se entrega por repositorio público).
**Repositorio:** código bajo Git (`main`); `.claude/` y `CLAUDE.md` quedan fuera del repositorio por decisión del usuario.
**Variables de entorno (definidas por el usuario):** `PYTHONHASHSEED=42` (reproducibilidad del hash de Python) y `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` (registro de experimentos de MLflow en un archivo SQLite local, porque el backend de archivos está en mantenimiento). Complementan las semillas fijas (42) del código, `.python-version` y las versiones fijadas con `==`.
**Acciones para reproducibilidad y calidad:** semillas fijas; holdout de 800 alumnos reservado **antes** de cualquier análisis (solo ids; `src/00_reservar_holdout.py` no se puede reejecutar); todo el preprocesamiento dentro de un `Pipeline` ajustado solo con entrenamiento; hashes sha256 de datos, código y modelo en la ficha del artefacto; scripts numerados `src/00…16`, ejecutables desde cualquier directorio.

---
## 2. Análisis de dataset inicial
**Fuente:** `ANEXO N°1 dataset.csv`: 4.060 filas × 10 columnas (`id, gpa, attendance, failed_courses, study_hours, scholarship, family_income, activities, library_use, dropout`). Etiqueta `dropout` = abandona los estudios **o se cambia de colegio** (24,8 %).
**Calidad:** 60 filas son **copias exactas** de otra (mismo `id`, 10 columnas idénticas) → se eliminan (queda 4.000 alumnos únicos). Nulos en 3 columnas: `gpa` 323, `attendance` 330, `study_hours` 341 (≈ 8 % c/u). Sin valores fuera de rango (`gpa` 1,76–7,0; `attendance` 0,48–1,0; `failed_courses` 0–6; ingreso 100.000–2.374.986 CLP).
**Aclaración de método:** el holdout (800 alumnos) se reservó antes del EDA; los estadísticos siguientes se calculan sobre **desarrollo (3.200 alumnos)**.

| Variable | Tipo | n nulos | Media | Desv. | Asimetría | Rango | AUC univariado |
|---|---|---|---|---|---|---|---|
| gpa | continua (escala 1–7) | 262 | 5,011 | 0,979 | −0,11 | 1,76–7,0 | 0,662 |
| attendance | continua (0–1) | 262 | 0,845 | 0,096 | −0,31 | 0,48–1,0 | 0,546 |
| failed_courses | conteo | 0 | 1,020 | 1,021 | 0,99 | 0–6 | 0,586 |
| study_hours | continua | 265 | 12,446 | 7,007 | **2,21** | 0–86,6 | 0,573 |
| scholarship | binaria | 0 | 0,338 | 0,473 | — | 0/1 | 0,536 |
| family_income (CLP) | continua | 0 | 902.098 | 388.701 | 0,16 | 100.000–2.302.348 | 0,594 |
| activities | conteo | 0 | 2,003 | 1,431 | 0,80 | 0–10 | 0,525 |
| library_use | continua | 0 | 1,499 | 0,769 | 0,18 | 0–4,17 | 0,522 |

**Hallazgos del análisis** (`reports/eda_resumen.txt`, figuras `reports/figuras/01–05`):
- Variables casi **independientes entre sí** (|r| máx. 0,045 Pearson / 0,043 Spearman); el PCA reparte la varianza casi por igual (21,6 / 20,5 / 19,9 / 19,3 / 18,7 %) → nada que reducir. Indicio de datos sintéticos.
- Distribuciones casi normales **cortadas en un límite** (censuras): `gpa` = 7,0 (69 filas), `attendance` = 1,0 (193), ingreso = 100.000 (58), ceros en `study_hours` (65) y `library_use` (81). `study_hours` tiene unos 17 valores > 40 separados del cuerpo (que llega a ~28 h).
- **Señal** (Mann-Whitney, corrección de Holm): fuerte en `gpa` (d de Cohen −0,59), clara en ingreso (−0,34), reprobadas (+0,32) y horas de estudio (−0,23); débil en asistencia y beca; **no significativas** `activities` (p Holm 0,056) y `library_use` (0,066). Con beca desertó el 20,9 %, sin beca el 26,8 % (χ² p = 0,0003).
- **Nulos no informativos:** la tasa de deserción con y sin nulo no difiere (p = 0,26 / 0,50 / 0,39).
- **Auditoría de fuga** (`reports/auditoria_fuga.txt`): 0 alertas ALTA/MEDIA; etiqueta barajada con el pipeline AUC 0,505/0,498 (el control del auditor da 0,500); fuga temporal y por grupo **no verificables** (no hay fecha ni colegio).

---
## 3. Selección de variables
Criterios: (1) pertinencia al momento de predicción, (2) señal univariada y pruebas de hipótesis, (3) ablación y **permutación** dentro del pipeline, (4) selección automática por fold (ANOVA, RFECV, L1, bosque), (5) bootstrap pareado contra el modelo completo.

| Variable | Importancia por permutación (ΔPR-AUC al barajar) | Decisión | Razón |
|---|---|---|---|
| gpa | 0,1296 | **Se mantiene** | Variable dominante; quitarla cuesta 0,09 de PR-AUC. Se entrega además un modelo **sin gpa** (sensibilidad) |
| family_income | 0,0525 | **Se mantiene** | Aporta; el modelo queda calibrado por tramo de ingreso |
| failed_courses | 0,0456 | **Se mantiene** | Aporta |
| study_hours | 0,0209 | **Se mantiene** | Marca diferencia entre quienes desertan y no |
| scholarship | 0,0121 | **Se mantiene** | Protege (20,9 % vs 26,8 %) |
| attendance | 0,0088 | **Se mantiene** | Débil pero estable en los 25 folds |
| library_use | 0,0035 | **Se descarta** | Ruido: barajarla mejora la métrica en el 32 % de los folds |
| activities | 0,0002 | **Se descarta** | Ruido: barajarla mejora la métrica en el 36 % de los folds |
| id | — | **Se descarta** | Identificador (AUC 0,493) |

**Resultado:** 6 variables rinden igual que las 8 (PR-AUC 0,4645 vs 0,4638; Δ +0,0006, IC95 [−0,006; 0,007]). Con 5 o menos variables el AUC empeora de forma demostrable (con 3: ΔAUC [−0,036; −0,014]). Los rankings de coeficientes, permutación, bosque y ANOVA concuerdan (Spearman 0,74–0,98). Evidencia: `reports/seleccion_fase11.txt`. **Desviación declarada:** la regla estricta de parsimonia daba 3 variables (Top-3 también cumple en PR-AUC); el usuario mantuvo 6 con el AUC (+0,022 [0,012; 0,032]) como criterio de desempate declarado.

---
## 4. Transformaciones
Todo el preprocesamiento vive **dentro del `Pipeline`** (`src/preproc.py`) y se ajusta solo con entrenamiento. Pasos: (1) limpieza sin estado: lectura numérica con formato chileno (coma decimal, punto de miles) y anulación de valores fuera de rango; (2) imputación por **mediana** (+ **indicador de nulo** en `gpa`, `attendance`, `study_hours`); (3) **estandarización** (`StandardScaler`, media 0 / desv. 1) de las variables continuas. No se aplica `log1p` (asimetría 2,21 < 2,5; ΔPR-AUC ≈ 0) ni se topea ningún valor.

Reglas de rango (máximos de negocio definidos por el usuario; fuera de rango → NaN → mediana):
```python
RANGOS = {
    "gpa": (1.0, 7.0),                      # escala chilena
    "attendance": (0.0, 1.0),
    "failed_courses": (0, 10),
    "study_hours": (0.0, 40.0),             # máximo de negocio (usuario): >40 se anula
    "family_income": (0.0, 5_000_000.0),    # CLP mensual; máximo de negocio (usuario)
    "activities": (0, np.inf),              # sin máximo definido aún (limitación declarada)
    "library_use": (0.0, 5.0),              # máximo de negocio (usuario)
}
```
Lectura de formato chileno:
```python
def _parsear(v, miles: bool) -> float:
    """Convierte un valor crudo a float con formato chileno; lo ilegible -> NaN."""
    if isinstance(v, (bool, np.bool_)):
        return np.nan
    if isinstance(v, str):
        s = v.strip().replace("$", "").replace(" ", "").replace(" ", "")
        if not s:
            return np.nan
        if "," in s:                       # coma decimal; los puntos son miles
            s = s.replace(".", "").replace(",", ".")
        elif miles and _MILES.fullmatch(s):
            s = s.replace(".", "")
        v = s
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan

```
Limpieza (extracto):
```python
def _limpieza(X, excluir=(), rangos=None, features=FEATURES):
    """Sin estado: valida entrada, selecciona columnas, parsea y anula lo imposible."""
    rangos = RANGOS if rangos is None else rangos
    if not isinstance(X, pd.DataFrame):
        raise TypeError("La entrada debe ser un pandas.DataFrame con las columnas crudas")
    if X.columns.duplicated().any():
        raise ValueError(f"Columnas duplicadas: {list(X.columns[X.columns.duplicated()])}")
    if len(X) == 0:
        raise ValueError("DataFrame vacío")
    faltan = [c for c in features if c not in X.columns]
    if faltan:  # fallar fuerte, no en silencio
        raise KeyError(f"Faltan columnas requeridas: {faltan}")
    cols = [c for c in features if c not in excluir]
    out = pd.DataFrame(index=X.index)
    for c in cols:
        s = X[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = np.nan
        elif pd.api.types.is_numeric_dtype(s):
            out[c] = s.astype(float)
        else:
            out[c] = s.map(lambda v, m=(c in COLUMNAS_CON_MILES): _parsear(v, m)).astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    antes = out.notna()
    for c, (lo, hi) in rangos.items():
        if c in out:
            out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
    if "scholarship" in out:
        out.loc[~out["scholarship"].isin([0.0, 1.0]), "scholarship"] = np.nan
    anuladas = (antes & out.isna()).sum()
    anuladas = anuladas[anuladas > 0]
    if len(anuladas):
        warnings.warn("Valores fuera de rango anulados (se imputarán): "
                      + ", ".join(f"{c}={n}" for c, n in anuladas.items()), UserWarning, stacklevel=2)
    return out

```
Artefacto entregable (exige solo las columnas del modelo):
```python
def construir_final(columnas, C: float = 1.0) -> Pipeline:
    """Artefacto entregable: exige SOLO las `columnas` del modelo (no las 8 crudas).
    Numéricamente equivalente a `limpieza -> prep(8) -> subconjunto -> LR` evaluado en CV
    (escalado e imputación son por columna; se verifica en src/11_entrenar_final.py)."""
    cols = list(columnas)
    nulos = [c for c in CON_NULOS if c in cols]
    cont = [c for c in cols if c != "scholarship"]
    rangos = {k: tuple(v) for k, v in RANGOS.items()}
    limpieza = FunctionTransformer(
        _limpieza, kw_args={"excluir": (), "rangos": rangos, "features": tuple(cols)},
        validate=False, feature_names_out=_nombres_limpieza)
    prep = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), cont),
         ("nulo", MissingIndicator(features="all"), nulos),
         ("beca", SimpleImputer(strategy="most_frequent"), ["scholarship"])],
        verbose_feature_names_out=False).set_output(transform="pandas")
    return _sellar(Pipeline([("limpieza", limpieza), ("prep", prep),
                             ("modelo", LogisticRegression(C=C, max_iter=2000))]))
```
**Reproducibilidad:** la regla queda *congelada dentro del artefacto* y se adjunta el sha256 de `preproc.py`; el modelo guardado se recarga en un proceso nuevo con predicción idéntica (`reports/pipeline_fase6.txt`).

---
## 5. Análisis de dataset trabajado
Comparación inicial (desarrollo, 3.200) vs trabajado (limpieza + imputación; `reports/anexo2_metricas.txt`, `reports/tablas/anexo2_dataset_antes_despues.csv`):

| Métrica | Inicial | Trabajado |
|---|---|---|
| Filas | 3.200 | 3.200 (sin eliminar ninguna) |
| Filas con ≥ 1 nulo | 733 (22,9 %) | **0** |
| Copias exactas | 60 (en el archivo original) | 0 |
| `study_hours`: máx. / asimetría | 86,6 / 2,21 | 34,9 / **0,11** (17 valores > 40 anulados e imputados) |
| `study_hours`: media / desv. | 12,45 / 7,01 | 12,17 / 5,67 |
| `gpa`: media / desv. | 5,011 / 0,979 | 5,011 / 0,938 |
| `attendance`: media / desv. | 0,845 / 0,096 | 0,845 / 0,092 |
| Variables continuas tras estandarizar | — | media 0,000 y desv. 1,000 (en train); test cercano, no exacto |

**Análisis:** (a) la limpieza elimina los nulos sin perder filas y trata el único problema de forma real (los 17 `study_hours` > 40, que dejaban la asimetría en 2,21); (b) la imputación por mediana **comprime** la distribución (la desviación de `gpa` baja ~4 %) y por eso los valores atípicos según IQR *suben* (gpa 12 → 26; attendance 14 → 28): es un efecto conocido de ese método, **se declara y no se corrige** porque los nulos no son informativos y la alternativa (KNN/iterativa) no mostró mejora; (c) `gpa`, ingreso, reprobadas y asistencia conservan su media, rango y asimetría; (d) las censuras (`gpa` = 7, `attendance` = 1, ingreso = 100.000) se conservan porque son informativas (ingreso = 100.000 → 46,6 % de deserción).

---
## 6. Definición de modelo
**Objetivo (mínimo viable):** ordenar a los alumnos por riesgo de deserción y **marcar al 20 % de mayor riesgo** para que el establecimiento intervenga de forma temprana, entregando un riesgo que se lea como probabilidad.
**Restricciones técnicas:** n = 4.000 alumnos únicos (3.200 de desarrollo); señal moderada (la mejor variable tiene AUC 0,66); sin columna de colegio ni de fecha (fuga por grupo y temporal no verificables; no se valida frente a colegios nuevos); etiqueta que mezcla abandono y cambio de colegio; sin diccionario de datos oficial (unidades y momento de medición son supuestos); variables casi independientes (indicio de datos sintéticos).
**Restricciones de negocio (definidas con el usuario):** capacidad de intervención ≈ 20 % de los alumnos; un falso negativo (dejar ir a un alumno en riesgo) pesa más que una falsa alarma; probabilidades calibradas; transparencia (variables interpretables); equidad vigilada por tramo de ingreso y beca; `gpa` legítima pero con modelo de sensibilidad **sin** `gpa`.
**Métrica principal:** PR-AUC (prevalencia 0,248), más recall y precisión en el top-k, lift, Brier y calibración. Nunca *accuracy*.
**Modelo base:** regresión logística (L2, `C = 1`), por ser interpretable, estable y mejor que todos los demás algoritmos (Fase 10: Random Forest, XGBoost, LightGBM, HistGB y árbol son peores con IC95 < 0).
**Referencias (benchmarks, mismos 25 folds):** tasa base PR-AUC 0,248 · regla «gpa más bajo» 0,391 · regresión de 3 variables 0,457.

---
## 7. Entrenamiento de modelo
Validación: `RepeatedStratifiedKFold` 5×5 (25 folds), semilla 42, sobre desarrollo. Código del entrenamiento final (`src/11_entrenar_final.py`):
```python
modelo = preproc.construir_final(cols).fit(X, y)   # cols = gpa, family_income, failed_courses, study_hours, scholarship, attendance
joblib.dump(modelo, "models/modelo_desercion_con_gpa.joblib")
```
Resultados fuera de fold (PR-AUC, media de 5 repeticiones; sin afinar):

| Modelo | Con gpa | Sin gpa |
|---|---|---|
| **Regresión logística** | **0,469** | **0,380** |
| Random Forest | 0,449 | 0,361 |
| XGBoost | 0,431 | 0,342 |
| LightGBM | 0,425 | 0,339 |
| HistGB | 0,408 | 0,323 |
| Árbol (prof. 3) | 0,348 | 0,311 |

**Modelo elegido (6 variables):** PR-AUC 0,4645 · AUC 0,7175 · Brier 0,1646 (tasa base 0,1866) · calibración: pendiente 0,966 (ideal 1). Un modelo sin calibrador. Artefacto: `models/modelo_desercion_con_gpa.joblib` + ficha `.json` (versiones, hashes, métricas calculadas por el pipeline, advertencias y limitaciones). Uso del modelo entregado (`src/17_predecir.py`, con pruebas): `.venv/bin/python src/17_predecir.py alumnos.csv --modelo con_gpa --salida riesgo.csv` → CSV con `id`, `probabilidad_riesgo` y `alerta` (p ≥ 0,3718); verifica el sha256 del modelo y avisa de valores ilegibles o fuera de rango. Los boosting sobreajustan (PR-AUC en entrenamiento 0,71–0,99 vs 0,41–0,45 en validación); la regresión logística no (0,476 vs 0,466).

---
## 8. Ajuste de entrenamiento de modelo
Afinado **anidado** (Optuna TPE, 30 pruebas, `MedianPruner`, semilla 42; externo = 5 folds, interno = 3) sobre LR, Random Forest, XGBoost y LightGBM, con y sin `gpa` (`reports/afinado_fase9.txt`).
- Boosting: XGBoost 0,431 → 0,450 y LightGBM 0,425 → 0,450 (+0,024 / +0,028); siguen por debajo de la regresión logística (0,471). Eligen árboles muy someros (profundidad 1–2): señal casi lineal.
- La búsqueda no sobreajusta (puntaje interno − externo entre −0,002 y +0,007).
**Corrección:** el usuario detectó que la LR afinada usó `liblinear`, que penaliza el intercepto (p media 0,334 vs 0,248; Brier 0,181). Confirmado por revisión independiente. Bien hecho (`lbfgs`/`saga`; `src/15_afinado_lr_corregido.py`, `reports/afinado_lr_corregido_fase9b.txt`), el afinado de la LR da ΔPR-AUC +0,0021 ± 0,0043 (3 de 5 folds) vs `C` = 1 y Brier 0,1649 vs 0,1646: no aporta, se mantiene `C` = 1. Las filas de LR afinada de las tablas originales se declaran con este defecto.

---
## 9. Hallazgos
**Pruebas funcionales del flujo** (`reports/pipeline_fase6.txt`, todas aprobadas): el escalado se ajusta solo con entrenamiento (media 0 / desv. 1 en train; test cercano, no exacto); signos de coeficientes coherentes y estables en 25 folds; el modelo guardado se recarga en un **proceso nuevo** con predicción idéntica; valores absurdos (gpa = 99, ingreso = 1e12, texto) dan la misma predicción que un dato faltante; falla explícita si falta una columna; etiqueta barajada con el pipeline real → AUC 0,505 (lineal) y 0,498 (árboles).
**Hallazgos de la revisión independiente (`python-pro`, `ml-engineer`) y su corrección:**
1. El modelo guardado leía las reglas de limpieza del `preproc.py` vigente (editarlo cambiaba las predicciones de 0,096 a 0,265) → reglas **congeladas dentro del artefacto** + sha256 del código.
2. Sin tope superior de ingreso, el modelo lineal extrapolaba a p ≈ 0 → máximos de negocio (5 M CLP, 40 h, 5,0).
3. El PASO 00 podía regenerarse borrando un solo archivo → ahora aborta si existe cualquiera de sus tres artefactos.
4. Una prueba de 0,661 de AUC parecía normal y era la **peor de 100 particiones** (media 0,718) → se corrigió cómo se presenta.
5. `liblinear` penaliza el intercepto (ver sección 8).
6. **Revisión final (`data-scientist` y `ml-engineer`, Opus), corregido:** la suite de tests fallaba con el modelo sin `gpa` (piso fijo de PR-AUC); la evidencia del afinado corregido solo existía fuera del proyecto; las fichas se podían falsificar (ahora hay sha256 y se contrastan con el modelo); reejecutar `11_entrenar_final.py` regeneraba una ficha con una afirmación refutada (ahora genera fichas y sumas, y es idempotente); el informe sobreafirmaba la calibración por tramo y la comparación de ECE.
7. **Pruebas de roturas a propósito** (`tests/romper_modelo.py`, `reports/roturas_fase13.txt`): 28 roturas con el modelo principal y 27 con el modelo sin `gpa` (etiqueta barajada, pocas filas, regularización extrema, sin indicadores de nulo, variable prohibida, reglas de rango alteradas, ficha falsificada…); todas detectadas por los 20 tests del artefacto (más 5 tests del script de uso).
**Hallazgos del modelo:** el equipo marcando al 20 % detecta ~39 % de quienes desertan con precisión 0,49 (lift 1,96); las alertas se concentran en los tramos de menor ingreso (marcados Q1 38 % vs Q5 6 %), en desarrollo el modelo está calibrado por tramo, pero **en el holdout no del todo** (Q2: real 0,347 vs predicha 0,264; Q3–Q5 sobreestimados); quitar `gpa` cuesta 0,09 de PR-AUC; no hay grupos naturales (K-Means, silhouette máx. 0,14).
**Limitaciones declaradas:** fuga temporal y por grupo no verificables; etiqueta mezclada; diccionario no oficial; datos con indicios de ser sintéticos; equidad solo por ingreso y beca; IC por alumnos (no por grupos) optimistas; el diccionario inicial se calculó con todos los datos (contaminación de exploración del holdout).

---
## 10. Ajuste de parámetros
Ajuste simple y de bajo riesgo en los **parámetros de uso** del modelo: el **umbral de decisión**. Se pasa del umbral por defecto (p ≥ 0,50) al **corte del 20 % de mayor riesgo** (p ≥ 0,3718), definido con la capacidad de intervención del equipo. Comparación en desarrollo (predicciones fuera de fold; por cada 1.000 alumnos, de los cuales desertan 248):

| Configuración | Marcados | Desertores detectados | Falsas alarmas | Precisión | Recall | F1 | Lift |
|---|---|---|---|---|---|---|---|
| **Antes:** umbral 0,50 | 73 | 44 | 29 | 0,601 | **0,176** | 0,273 | 2,42 |
| **Después:** top 20 % (p ≥ 0,3718) | 200 | **97** | 103 | 0,487 | **0,392** | **0,434** | 1,96 |

**Lectura:** con el umbral por defecto el sistema casi no alerta (solo 7 % de alumnos) y deja pasar 8 de cada 10 desertores. Con el corte del 20 % se **detecta más del doble** (44 → 97 por cada 1.000) a costa de más falsas alarmas (29 → 103) y algo menos de precisión; el F1 sube de 0,273 a 0,434. Es un cambio de configuración (no se reentrena nada) y es reversible.
**Verificación con el holdout** (800 alumnos, evaluado **una sola vez** con el corte fijado en desarrollo; la comparación «antes/después» de arriba es solo de desarrollo, el holdout no se vuelve a mirar con otro umbral): M1 PR-AUC 0,534 [0,461; 0,609], AUC 0,763, marca 17,8 %, precisión 0,570, recall 0,407, lift 2,29. Marcando el mismo número de alumnos supera a la regla «`gpa` más bajo» (precisión 0,570 vs 0,423; IC95 de la diferencia > 0) y **no se distingue** de la regresión de 3 variables (0,521). Resultó mejor que en desarrollo por azar favorable (PR-AUC y AUC en los percentiles 96–98 de 50 particiones): esperar ≈ 0,48 de PR-AUC. El modelo sin `gpa` no supera a la regla `gpa` de forma demostrable. Ver `reports/RESUMEN.md` sección 10.
