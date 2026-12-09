"""Esquema de validación único (Fase 5, aprobado): fuente de verdad para TODAS las fases.

Solo desarrollo (data/dev.csv). RepeatedStratifiedKFold 5x5 (25 folds), semilla 42,
estratificado por `dropout`. No hay colegio ni fecha: no se valida frente a colegios nuevos.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

RAIZ = Path(__file__).resolve().parent.parent
SEMILLA = 42
N_SPLITS, N_REPEATS = 5, 5
TARGET = "dropout"
PREVALENCIA_DEV = None  # se calcula al cargar


def cargar_dev() -> pd.DataFrame:
    """Devuelve SOLO desarrollo; falla si el holdout no está reservado."""
    if not (RAIZ / "reports" / "holdout_ids.csv").exists():
        raise FileNotFoundError("Falta reports/holdout_ids.csv: ejecutar el PASO 00 antes de analizar")
    d = pd.read_csv(RAIZ / "data" / "dev.csv")
    ids_h = set(pd.read_csv(RAIZ / "reports" / "holdout_ids.csv")["id"])
    assert ids_h.isdisjoint(d["id"]), "dev contiene ids del holdout"
    return d


def cv():
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEMILLA)


def folds(d: pd.DataFrame):
    """Genera (n_fold, idx_train, idx_test) idénticos en todas las fases."""
    for i, (tr, te) in enumerate(cv().split(d, d[TARGET])):
        yield i, tr, te
