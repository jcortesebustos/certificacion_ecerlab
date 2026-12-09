"""Fase 7 — Benchmarks ingenuos en los MISMOS 25 folds (src/validacion.py). Solo dev.

  B1 tasa base            : constante = prevalencia del train del fold (PR-AUC = prevalencia, AUC = 0,5)
  B2 regla ingenua gpa    : riesgo = gpa MÁS BAJO (nulos -> mediana del train del fold)
  B3 regla ingenua fallos : riesgo = MÁS asignaturas reprobadas (empates al azar, semilla fija)
  B4 regresión 3 variables: gpa + failed_courses + family_income (benchmark exigente, con gpa)
  B5 regresión 2 variables: failed_courses + family_income (benchmark exigente, SIN gpa)
Métricas por fold: PR-AUC, AUC, precisión/recall/lift en top 5/10/20/30 %, Brier (si hay probabilidad).
Salida: reports/tablas/benchmarks_folds.csv y benchmarks_resumen.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

TOPK = (0.05, 0.10, 0.20, 0.30)
pd.options.display.width = 220
pd.options.display.float_format = "{:,.3f}".format


def regresion(cols):
    return Pipeline([
        ("limpieza", preproc._paso_limpieza(False)),
        ("sel", ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")),
                                                   ("e", StandardScaler())]), list(cols))],
                                  verbose_feature_names_out=False)),
        ("modelo", LogisticRegression(max_iter=2000)),
    ])


def topk(y, s, frac, rng):
    """Marca el top frac por score descendente; empates al azar (semilla fija)."""
    n = len(y)
    k = int(round(frac * n))
    orden = np.lexsort((rng.random(n), -s))
    sel = orden[:k]
    prec = y[sel].mean()
    return prec, y[sel].sum() / y.sum(), prec / y.mean()


def metricas(nombre, y, s, p, rng):
    f = {"modelo": nombre, "PR_AUC": average_precision_score(y, s),
         "AUC": roc_auc_score(y, s), "prevalencia_test": y.mean()}
    if p is not None:
        f["Brier"] = brier_score_loss(y, p)
    for fr in TOPK:
        pr, rc, lf = topk(y, s, fr, rng)
        f[f"prec@{int(fr * 100)}"], f[f"rec@{int(fr * 100)}"], f[f"lift@{int(fr * 100)}"] = pr, rc, lf
    return f


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    filas = []
    for i, tr, te in V.folds(d):
        rng = np.random.default_rng(V.SEMILLA + i)
        yte, Xtr, Xte = y[te], X.iloc[tr], X.iloc[te]
        # B1 tasa base
        p0 = y[tr].mean()
        filas.append({"fold": i, **metricas("B1 tasa base", yte, np.full(len(te), p0), np.full(len(te), p0), rng)})
        # B2 gpa bajo = riesgo
        med = Xtr["gpa"].median()
        filas.append({"fold": i, **metricas("B2 regla: gpa más bajo", yte, -Xte["gpa"].fillna(med).to_numpy(), None, rng)})
        # B3 más reprobadas = riesgo
        filas.append({"fold": i, **metricas("B3 regla: más reprobadas", yte, Xte["failed_courses"].to_numpy(float), None, rng)})
        # B4 / B5 regresión simple
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for nombre, cols in [("B4 regresión 3 vars (con gpa)", ["gpa", "failed_courses", "family_income"]),
                                 ("B5 regresión 2 vars (sin gpa)", ["failed_courses", "family_income"])]:
                m = regresion(cols).fit(Xtr, y[tr])
                p = m.predict_proba(Xte)[:, 1]
                filas.append({"fold": i, **metricas(nombre, yte, p, p, rng)})
    F = pd.DataFrame(filas)
    (RAIZ / "reports" / "tablas").mkdir(parents=True, exist_ok=True)
    F.to_csv(RAIZ / "reports" / "tablas" / "benchmarks_folds.csv", index=False)

    print(f"Folds: {F.fold.nunique()} (RepeatedStratifiedKFold {V.N_SPLITS}x{V.N_REPEATS}, semilla {V.SEMILLA}); "
          f"alumnos por fold de prueba ≈ {len(d) // V.N_SPLITS}; prevalencia dev = {y.mean():.3f}")
    cols = ["PR_AUC", "AUC", "Brier", "prec@10", "rec@10", "lift@10", "prec@20", "rec@20", "lift@20", "prec@30", "rec@30", "lift@30"]
    cols = [c for c in cols if c in F]
    ag = F.groupby("modelo")[cols].agg(["mean", "std"])
    res = pd.DataFrame({c: ag[c]["mean"].map("{:.3f}".format) + " ± " + ag[c]["std"].map("{:.3f}".format) for c in cols})
    print("\nMedia ± desviación entre los 25 folds:")
    print(res.to_string())
    ag.to_csv(RAIZ / "reports" / "tablas" / "benchmarks_resumen.csv")

    print("\nTop-k 5 % (más estricto):")
    print(F.groupby("modelo")[["prec@5", "rec@5", "lift@5"]].mean().to_string())

    print("\nDiferencia PAREADA por fold de PR-AUC (benchmark exigente B4 − regla B2), media ± sd:")
    w = F.pivot(index="fold", columns="modelo", values="PR_AUC")
    for a, b in [("B4 regresión 3 vars (con gpa)", "B2 regla: gpa más bajo"),
                 ("B4 regresión 3 vars (con gpa)", "B1 tasa base"),
                 ("B5 regresión 2 vars (sin gpa)", "B1 tasa base"),
                 ("B2 regla: gpa más bajo", "B1 tasa base"),
                 ("B3 regla: más reprobadas", "B1 tasa base")]:
        dd = w[a] - w[b]
        print(f"  {a} − {b}: {dd.mean():+.4f} ± {dd.std():.4f} (mejora en {100 * (dd > 0).mean():.0f} % de los folds)")
    print("\nNota: la desviación entre folds incluye varianza compartida; la comparación formal con IC95 "
          "(bootstrap pareado) va en la Fase 10.")


if __name__ == "__main__":
    main()
