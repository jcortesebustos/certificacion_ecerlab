"""Uso del modelo: calcula el riesgo de deserción de alumnos desde un CSV y marca la alerta con el umbral de la ficha.

Ejemplo:
  .venv/bin/python src/17_predecir.py alumnos.csv --modelo con_gpa --salida riesgo.csv

Entrada: CSV con las columnas crudas que exige la ficha (con_gpa: gpa, family_income, failed_courses, study_hours, scholarship,
attendance; sin_gpa: las mismas sin gpa). Pueden venir columnas extra (se ignoran) y una columna `id` (se conserva).
Los valores van en FORMATO CHILENO (coma decimal; punto de miles). Se leen como texto y los interpreta el mismo código del modelo.
Salida: CSV con `id` (o número de fila), `probabilidad_riesgo` y `alerta` (1 si probabilidad >= umbral de la ficha).
Antes de predecir verifica el sha256 del modelo, de preproc.py y de la ficha. NO modifica nada del proyecto.
Avisos: cuenta los valores fuera de rango (se anulan e imputan) y los ILEGIBLES (p. ej. «900,000», «85%», «Sí»), que el modelo
imputa en silencio; un valor ilegible degrada la predicción de esa fila: revisar la entrada si aparecen.
"""
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402

NULOS_TEXTO = {"", "na", "nan", "n/a", "null", "none", "-", "?"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cargar_modelo(variante: str):
    """Carga el artefacto verificando sus hashes contra la ficha; falla fuerte si algo no coincide."""
    ficha_ruta = RAIZ / "models" / f"modelo_desercion_{variante}.json"
    ficha = json.loads(ficha_ruta.read_text(encoding="utf-8"))
    ruta = RAIZ / "models" / ficha["artefacto"]
    if sha(ruta) != ficha["hashes_sha256"]["modelo.joblib"]:
        raise SystemExit(f"ERROR: el modelo {ruta.name} no coincide con el hash de su ficha; no se usa.")
    if sha(RAIZ / "src" / "preproc.py") != ficha["hashes_sha256"]["preproc.py"]:
        raise SystemExit("ERROR: src/preproc.py cambió desde el entrenamiento; las predicciones no serían las del modelo evaluado.")
    return joblib.load(ruta), ficha


def contar_ilegibles(crudo: pd.DataFrame, cols) -> dict:
    """Valores no vacíos que el parser del modelo no puede leer (se imputarían en silencio)."""
    out = {}
    for c in cols:
        s = crudo[c].astype(str).str.strip()
        presente = ~s.str.lower().isin(NULOS_TEXTO)
        leido = s.map(lambda v: preproc._parsear(v, c in preproc.COLUMNAS_CON_MILES))
        n = int((presente & leido.isna()).sum())
        if n:
            out[c] = n
    return out


PISO_INGRESO_OBSERVADO = 100_000  # mínimo observado en desarrollo (no verificado como piso real)


def ingresos_sospechosos(crudo: pd.DataFrame, cols) -> int:
    """Ingresos legibles pero bajo el mínimo observado (p. ej. «900,000» en formato EE. UU. se lee como 900 CLP)."""
    if "family_income" not in cols:
        return 0
    v = crudo["family_income"].astype(str).str.strip().map(lambda x: preproc._parsear(x, True))
    return int((v < PISO_INGRESO_OBSERVADO).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("entrada", type=Path, help="CSV con los alumnos")
    ap.add_argument("--modelo", choices=["con_gpa", "sin_gpa"], default="con_gpa")
    ap.add_argument("--salida", type=Path, default=None, help="CSV de salida (por defecto <entrada>_riesgo.csv)")
    ap.add_argument("--sep", default=",", help="separador del CSV de entrada (por defecto «,»; usar «;» si viene de Excel chileno)")
    a = ap.parse_args(argv)

    if not a.entrada.is_file():
        raise SystemExit(f"ERROR: no existe el archivo de entrada: {a.entrada}")
    modelo, ficha = cargar_modelo(a.modelo)
    cols = ficha["columnas_crudas_requeridas"]
    umbral = ficha["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"]["umbral_probabilidad"]
    crudo = pd.read_csv(a.entrada, dtype=str, keep_default_na=False, sep=a.sep)
    faltan = [c for c in cols if c not in crudo.columns]
    if faltan:
        raise SystemExit(f"ERROR: faltan columnas en {a.entrada.name}: {faltan}. Requeridas: {cols}")
    if len(crudo) == 0:
        raise SystemExit("ERROR: el CSV no tiene filas.")

    ilegibles = contar_ilegibles(crudo, cols)
    n_bajo = ingresos_sospechosos(crudo, cols)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        p = modelo.predict_proba(crudo[cols])[:, 1]
    ident = crudo["id"] if "id" in crudo.columns else pd.Series(np.arange(1, len(crudo) + 1), name="fila")
    salida = pd.DataFrame({ident.name: ident.values, "probabilidad_riesgo": np.round(p, 4), "alerta": (p >= umbral).astype(int)})
    destino = a.salida or a.entrada.with_name(a.entrada.stem + "_riesgo.csv")
    salida.to_csv(destino, index=False)

    print(f"Modelo: {ficha['artefacto']} (sha256 verificado) | umbral de alerta: p ≥ {umbral}")
    print(f"Alumnos: {len(salida)} | con alerta: {int(salida['alerta'].sum())} ({100 * salida['alerta'].mean():.1f} %) | "
          f"riesgo medio: {p.mean():.3f}")
    for w in avisos:
        if "fuera de rango" in str(w.message):
            print(f"AVISO: {w.message}")
    if ilegibles:
        print("AVISO: valores ILEGIBLES imputados en silencio por el modelo (revisar el formato de entrada; usar coma decimal y punto de miles): "
              + ", ".join(f"{c}={n}" for c, n in ilegibles.items()))
    if n_bajo:
        print(f"AVISO: {n_bajo} ingreso(s) familiar(es) bajo {PISO_INGRESO_OBSERVADO:,} CLP (el mínimo observado en los datos de entrenamiento): "
              "¿formato EE. UU. («900,000») o miles faltantes? El modelo los lee tal cual y su riesgo puede estar mal estimado.".replace(",", ".", 1))
    print(f"Resultado: {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
