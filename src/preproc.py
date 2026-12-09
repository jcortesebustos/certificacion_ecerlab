"""Preprocesamiento 100 % dentro del Pipeline (Fase 6). Datos CHILENOS.

Decisiones aprobadas (docs/sesion_01_encuadre.md):
  - `id` no es feature; se ignoran columnas sobrantes.
  - Limpieza SIN estado (FunctionTransformer): valores imposibles -> NaN (con aviso y recuento).
    NO se topea nada.
  - Formato numérico chileno en texto: la COMA es decimal ("5,2"); el PUNTO es separador de
    miles ("1.042.295"). `family_income` acepta miles con punto y "$"; en las demás columnas
    (todas < 1.000 por dominio) un punto solo puede ser decimal.
  - Máximos de negocio definidos por el usuario: family_income 5.000.000 CLP, study_hours 40,
    library_use 5,0. Fuera de rango -> NaN (esto reemplaza la decisión 4 original: study_hours > 40
    ya no se deja intacto; son 17 filas en dev).
  - Reglas congeladas DENTRO del artefacto (kw_args): editar este archivo después no cambia
    las predicciones de un modelo ya guardado. Se adjunta el sha256 de este archivo.
  - Imputación por mediana (solo train) + indicador de nulo. Censuras se conservan.
  - StandardScaler solo en la variante lineal; árboles sin escalar.
  - Variante `sin_gpa=True` para el análisis de sensibilidad aprobado.
"""
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEMILLA = 42
FEATURES = ("gpa", "attendance", "failed_courses", "study_hours",
            "scholarship", "family_income", "activities", "library_use")
CON_NULOS = ("gpa", "attendance", "study_hours")  # columnas con indicador de nulo
# Rangos válidos (reglas de coherencia del EDA). Fuera de rango -> NaN, no se topea.
RANGOS = {
    "gpa": (1.0, 7.0),                      # escala chilena
    "attendance": (0.0, 1.0),
    "failed_courses": (0, 10),
    "study_hours": (0.0, 40.0),             # máximo de negocio (usuario): >40 se anula
    "family_income": (0.0, 5_000_000.0),    # CLP mensual; máximo de negocio (usuario)
    "activities": (0, np.inf),              # sin máximo definido aún (limitación declarada)
    "library_use": (0.0, 5.0),              # máximo de negocio (usuario)
}
COLUMNAS_CON_MILES = ("family_income",)     # el punto es separador de miles solo aquí
_MILES = re.compile(r"\d{1,3}(\.\d{3})+")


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


def _nombres_limpieza(transformer, input_features=None):
    """Nombres de salida de la limpieza (a nivel de módulo para que joblib la guarde)."""
    kw = transformer.kw_args
    return np.array([c for c in kw["features"] if c not in kw["excluir"]], dtype=object)


def _paso_limpieza(sin_gpa: bool) -> FunctionTransformer:
    excluir = ("gpa",) if sin_gpa else ()
    # Reglas congeladas dentro del artefacto: copia profunda de RANGOS en este momento.
    rangos = {k: tuple(v) for k, v in RANGOS.items()}
    return FunctionTransformer(
        _limpieza, kw_args={"excluir": excluir, "rangos": rangos, "features": tuple(FEATURES)},
        validate=False, feature_names_out=_nombres_limpieza)


def _columnas(sin_gpa: bool):
    cols = [c for c in FEATURES if not (sin_gpa and c == "gpa")]
    nulos = [c for c in CON_NULOS if c in cols]
    return cols, nulos


def _preprocesador(escalar: bool, sin_gpa: bool) -> ColumnTransformer:
    cols, nulos = _columnas(sin_gpa)
    cont = [c for c in cols if c != "scholarship"]
    imp = SimpleImputer(strategy="median")
    num = Pipeline([("imp", imp), ("esc", StandardScaler())]) if escalar else imp
    return ColumnTransformer(
        [("num", num, cont),
         ("nulo", MissingIndicator(features="all"), nulos),  # binarios: sin escalar
         ("beca", SimpleImputer(strategy="most_frequent"), ["scholarship"])],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def sha256_preproc() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sellar(p: Pipeline) -> Pipeline:
    p.sha256_preproc_ = sha256_preproc()  # trazabilidad: código con el que se construyó
    return p


def construir(modelo, escalar: bool = False, sin_gpa: bool = False) -> Pipeline:
    """Pipeline genérico: limpieza -> preprocesador -> `modelo` (cualquier clasificador)."""
    return _sellar(Pipeline([
        ("limpieza", _paso_limpieza(sin_gpa)),
        ("prep", _preprocesador(escalar=escalar, sin_gpa=sin_gpa)),
        ("modelo", modelo),
    ]))


def construir_lineal(sin_gpa: bool = False, C: float = 1.0) -> Pipeline:
    return _sellar(Pipeline([
        ("limpieza", _paso_limpieza(sin_gpa)),
        ("prep", _preprocesador(escalar=True, sin_gpa=sin_gpa)),
        ("modelo", LogisticRegression(C=C, max_iter=2000)),
    ]))


def construir_arboles(sin_gpa: bool = False, **kw) -> Pipeline:
    params = dict(random_state=SEMILLA)
    params.update(kw)
    return _sellar(Pipeline([
        ("limpieza", _paso_limpieza(sin_gpa)),
        ("prep", _preprocesador(escalar=False, sin_gpa=sin_gpa)),
        ("modelo", HistGradientBoostingClassifier(**params)),
    ]))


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
