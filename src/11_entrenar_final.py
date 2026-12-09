"""Fase 13 (parcial) — Entrena y empaqueta los artefactos FINALES con TODO el desarrollo. NO toca el holdout.

Elección aprobada por el usuario (2026-12-09), declarada ANTES del holdout en docs/eleccion_modelo.md:
  M1 con gpa : regresión logística C=1 con 6 variables (gpa, family_income, failed_courses, study_hours, scholarship, attendance)
  M2 sin gpa : las mismas sin gpa (sensibilidad aprobada)
  Corte: top 20 % -> umbral de probabilidad FIJADO con las predicciones fuera de fold de dev (promedio de 5 repeticiones).
Las métricas de la ficha se CALCULAN aquí a partir de las predicciones fuera de fold; no se escriben a mano.
Salidas: models/modelo_desercion_{con_gpa,sin_gpa}.joblib y su ficha .json
"""
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

spec = importlib.util.spec_from_file_location("eq", RAIZ / "src" / "10_calibracion_equidad_umbral.py")
eq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eq)

FRACCION_CORTE = 0.20
VARIANTES = {
    "con_gpa": ("M1 (6 vars, con gpa)", "M1"),
    "sin_gpa": ("M2 (5 vars, sin gpa)", "M2"),
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    return float((g.size() / len(y) * (g["p"].mean() - g["y"].mean()).abs()).sum())


def main():
    warnings.simplefilter("ignore")
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    oof = np.load(RAIZ / "reports" / "oof" / "fase11_modelos_oof.npz")
    assert (oof["ids"] == d["id"].to_numpy()).all()
    (RAIZ / "models").mkdir(exist_ok=True)
    resumen = {}
    for var, (nombre, clave) in VARIANTES.items():
        cols = eq.MODELOS[nombre]
        modelo = preproc.construir_final(cols).fit(X, y)

        # equivalencia numérica con el pipeline evaluado en CV (8 columnas + subconjunto)
        ref = eq.pipe(cols).fit(X, y)
        dif = np.abs(modelo.predict_proba(X)[:, 1] - ref.predict_proba(X)[:, 1]).max()
        assert dif < 1e-5, f"artefacto final difiere del pipeline evaluado: {dif}"

        P = oof[clave]  # (5, n) predicciones fuera de fold
        prom = P.mean(axis=0)
        k = int(round(FRACCION_CORTE * len(prom)))
        umbral = float(np.round(np.sort(prom)[::-1][k - 1], 4))
        marc = prom >= umbral
        tp = int(y[marc].sum())
        metricas = {
            "PR_AUC_cv_fuera_de_fold": float(np.mean([average_precision_score(y, P[r]) for r in range(5)])),
            "AUC_cv_fuera_de_fold": float(np.mean([roc_auc_score(y, P[r]) for r in range(5)])),
            "Brier_cv_fuera_de_fold": float(np.mean([brier_score_loss(y, P[r]) for r in range(5)])),
            "ECE_cv_fuera_de_fold": float(np.mean([ece(y, P[r]) for r in range(5)])),
            "prevalencia_dev": float(y.mean()),
            "corte_top_20pct": {"umbral_probabilidad": umbral, "marcados_dev_pct": float(100 * marc.mean()),
                                "precision_dev": tp / int(marc.sum()), "recall_dev": tp / int(y.sum()),
                                "lift_dev": (tp / int(marc.sum())) / float(y.mean())},
        }
        ruta = RAIZ / "models" / f"modelo_desercion_{var}.joblib"
        joblib.dump(modelo, ruta)

        # recarga en PROCESO NUEVO y comparación de predicciones
        cod = ("import sys,joblib,pandas as pd;sys.path.insert(0,sys.argv[1]);m=joblib.load(sys.argv[2]);"
               "d=pd.read_csv(sys.argv[3]).head(200);print(','.join(repr(float(v)) for v in m.predict_proba(d)[:,1]))")
        sal = subprocess.run([sys.executable, "-I", "-c", cod, str(RAIZ / "src"), str(ruta), str(RAIZ / "data" / "dev.csv")],
                             capture_output=True, text=True, check=True).stdout.strip().split(",")
        nuevo = np.array([float(v) for v in sal])
        assert np.abs(nuevo - modelo.predict_proba(d.head(200))[:, 1]).max() < 1e-12, "predicción cambia tras recargar"

        coef = pd.Series(modelo.named_steps["modelo"].coef_[0], index=modelo[:-1].get_feature_names_out())
        ficha = {
            "artefacto": ruta.name, "variante": var, "algoritmo": "LogisticRegression(C=1.0, l2) dentro de Pipeline sklearn",
            "creado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "objetivo": "riesgo de deserción (abandona o se cambia de colegio), K-12 Chile",
            "columnas_crudas_requeridas": cols, "columnas_modelo": list(modelo[:-1].get_feature_names_out()),
            "coeficientes_estandarizados": {k: float(v) for k, v in coef.items()},
            "intercepto": float(modelo.named_steps["modelo"].intercept_[0]),
            "reglas_limpieza": {k: list(map(float, v)) for k, v in modelo.named_steps["limpieza"].kw_args["rangos"].items() if k in cols},
            "metricas_calculadas_por_el_pipeline": metricas,
            "validacion": "RepeatedStratifiedKFold 5x5 semilla 42 sobre dev (3.200 alumnos únicos); holdout 800 reservado en PASO 00",
            "equivalencia_con_pipeline_evaluado_max_abs_dif": float(dif),
            "versiones": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                          "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
            "hashes_sha256": {"preproc.py": sha(RAIZ / "src" / "preproc.py"), "validacion.py": sha(RAIZ / "src" / "validacion.py"),
                              "requirements.txt": sha(RAIZ / "requirements.txt"),
                              "dataset_original": sha(RAIZ / "data" / "ANEXO_N1_dataset.csv"), "dev.csv": sha(RAIZ / "data" / "dev.csv"),
                              "holdout_ids.csv": sha(RAIZ / "reports" / "holdout_ids.csv"), "modelo.joblib": sha(ruta)},
            "advertencias": [
                "Cargar con `sys.path` incluyendo src/ (el pickle referencia preproc._limpieza).",
                "Valores fuera de rango se anulan (NaN) y se imputan con la mediana de entrenamiento; se emite un UserWarning con el recuento.",
                "Formato numérico chileno aceptado en texto: coma decimal, punto separador de miles (solo family_income).",
                "El corte es un umbral de probabilidad FIJO fijado en desarrollo; no recalcular percentiles sobre datos nuevos.",
                "Las alertas se concentran en los tramos de menor ingreso. La calibración por tramo se verificó en desarrollo; en el holdout los tramos Q1–Q2 quedaron subestimados (Q2: real 0,347 vs predicha 0,264) y Q3–Q5 sobreestimados (reports/holdout_fase12.txt).",
            ],
            "limitaciones": [
                "No hay colegio ni fecha: fuga por grupo y temporal no verificables; no validado frente a colegios nuevos.",
                "La etiqueta mezcla abandono y cambio de colegio.",
                "Sin diccionario de datos oficial: unidades y momento de medición de las variables son supuestos del usuario.",
                "Datos con señales de ser sintéticos (variables casi independientes, |r| <= 0,05).",
                "Equidad evaluada solo por tramos de ingreso y beca (no hay género ni otros atributos sensibles).",
                "Sin máximo definido para activities (variable descartada del modelo final).",
                "Texto ilegible se imputa en silencio con la mediana/moda (p. ej. beca «Sí» o booleana, asistencia «85%», ingreso en formato EE. UU. «900,000» que se lee como 900 CLP); el aviso solo cuenta valores fuera de rango. Entregar valores en formato chileno.",
                "Holdout (800 alumnos): ECE 0,049 comparable con el de dev solo con submuestras de igual tamaño (n=800); los IC por alumnos son optimistas.",
                "Evaluación de equidad (holdout): marcados Q1 41 % vs Q5 4,5 %; recall 0,61 vs 0,125; con beca 0,27 vs sin beca 0,48.",
            ],
        }
        prev = RAIZ / "models" / f"modelo_desercion_{var}.json"
        antes = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else {}
        if antes.get("creado_utc"):  # conservar la fecha de creación y el commit evaluado para que reejecutar sea idempotente
            ficha["creado_utc"] = antes["creado_utc"]
        if antes.get("commit_git_estado_evaluado"):
            ficha["commit_git_estado_evaluado"] = antes["commit_git_estado_evaluado"]
        ficha["errata_2026-12-09"] = ("advertencia de calibración por tramo y limitaciones ampliadas tras la revisión independiente final; "
                                      "métricas y artefacto sin cambios.")
        (RAIZ / "models" / f"modelo_desercion_{var}.json").write_text(json.dumps(ficha, indent=2, ensure_ascii=False), encoding="utf-8")
        resumen[var] = (ruta.name, umbral, metricas, dif, ficha["hashes_sha256"]["modelo.joblib"])
        print(f"[{var}] {ruta.name}  sha256={ficha['hashes_sha256']['modelo.joblib'][:16]}…  columnas requeridas={cols}")
        print(f"        PR-AUC {metricas['PR_AUC_cv_fuera_de_fold']:.4f}  AUC {metricas['AUC_cv_fuera_de_fold']:.4f}  "
              f"Brier {metricas['Brier_cv_fuera_de_fold']:.4f}  ECE {metricas['ECE_cv_fuera_de_fold']:.4f}")
        c = metricas["corte_top_20pct"]
        print(f"        Corte: p >= {c['umbral_probabilidad']}  marcados en dev {c['marcados_dev_pct']:.1f} %  "
              f"precisión {c['precision_dev']:.3f}  recall {c['recall_dev']:.3f}  lift {c['lift_dev']:.2f}")
        print(f"        equivalencia con pipeline evaluado: max|Δp| = {dif:.2e}; recarga en proceso nuevo: sin cambio")
    # sumas de verificación de las fichas (las verifica tests/test_modelo.py)
    arch = ["modelo_desercion_con_gpa.json", "modelo_desercion_sin_gpa.json", "referencia_monitoreo.json"]
    (RAIZ / "models" / "SHA256SUMS").write_text("".join(f"{sha(RAIZ / 'models' / a)}  {a}\n" for a in arch), encoding="utf-8")
    print("\nHOLDOUT NO TOCADO: este script no lee data/ANEXO_N1_dataset.csv más que para su hash.")


if __name__ == "__main__":
    main()
