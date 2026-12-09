"""Fase 10 — Comparación estadística: bootstrap PAREADO de 2.000 remuestras por ALUMNOS. Solo dev.

Datos: predicciones fuera de fold (Fase 8: 5 repeticiones; Fase 9: 1 repetición; benchmarks recalculados
aquí con los mismos folds). Cada remuestra de alumnos se aplica a TODOS los modelos (pareado) y la métrica
se calcula por repeticion y se promedia. Diferencia = modelo − referencia (signo explícito).
Métricas: PR-AUC (principal), AUC, recall en el top 20 %.
No hay columna de colegio: el bootstrap POR GRUPOS (cluster) no es posible y se declara.
Salida: reports/tablas/comparacion_bootstrap.csv
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import validacion as V  # noqa: E402

B = 2000
S = V.SEMILLA
pd.options.display.width = 250
pd.options.display.float_format = "{:,.4f}".format


def cargar_benchmarks(d, X, y):
    """Reconstruye las predicciones fuera de fold de B1–B5 con los mismos 25 folds."""
    spec = importlib.util.spec_from_file_location("bm", RAIZ / "src" / "04_benchmarks.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    out = {k: np.full((V.N_REPEATS, len(d)), np.nan) for k in ("B1", "B2", "B3", "B4", "B5")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, tr, te in V.folds(d):
            r = i // V.N_SPLITS
            out["B1"][r, te] = y.mean()  # constante exacta (evita seudo-orden por fold)
            out["B2"][r, te] = -X.iloc[te]["gpa"].fillna(X.iloc[tr]["gpa"].median()).to_numpy()
            out["B3"][r, te] = X.iloc[te]["failed_courses"].to_numpy(float)
            out["B4"][r, te] = bm.regresion(["gpa", "failed_courses", "family_income"]).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            out["B5"][r, te] = bm.regresion(["failed_courses", "family_income"]).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return out


def recall_topk(y, s, frac=0.20):
    k = int(round(frac * len(y)))
    orden = np.argsort(-s, kind="stable")[:k]
    return y[orden].sum() / max(y.sum(), 1)


def metricas(idx, series, y):
    """(n_series, 5 repeticiones, 3 métricas) para una remuestra de alumnos."""
    yb = y[idx]
    out = np.full((len(series), V.N_REPEATS, 3), np.nan)
    for j, (nombre, P) in enumerate(series.items()):
        for r in range(P.shape[0]):
            s = P[r, idx]
            out[j, r] = (average_precision_score(yb, s), roc_auc_score(yb, s), recall_topk(yb, s))
    return out


def lote(idxs, series, y):
    warnings.simplefilter("ignore")
    return np.stack([metricas(i, series, y) for i in idxs])


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    ids = d["id"].to_numpy()
    f8 = np.load(RAIZ / "reports" / "oof" / "fase8_oof.npz")
    f9 = np.load(RAIZ / "reports" / "oof" / "fase9_oof.npz")
    assert (f8["ids"] == ids).all() and (f9["ids"] == ids).all() and (f8["y"] == y).all()

    series = cargar_benchmarks(d, X, y)
    nombres8 = {"LR": "LR", "RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "LGBM", "HistGB": "HGB", "Arbol_prof3": "Arbol3"}
    for k8, c in nombres8.items():
        for var in ("con_gpa", "sin_gpa"):
            series[f"{c}|{var[:3]}"] = f8[f"{k8}|{var}"]
    for k9, c in {"LR": "LRaf", "RandomForest": "RFaf", "XGBoost": "XGBaf", "LightGBM": "LGBMaf"}.items():
        for var in ("con_gpa", "sin_gpa"):
            series[f"{c}|{var[:3]}"] = f9[f"{k9}|{var}"][None, :]  # una sola repeticion
    nm = list(series)

    rng = np.random.default_rng(S)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    trozos = np.array_split(idx, 16)
    res = Parallel(n_jobs=8)(delayed(lote)(t, series, y) for t in trozos)
    M = np.concatenate(res)  # (B, n_series, R, 3)

    def serie(nombre, m, R):  # (B,) promedio sobre las primeras R repeticiones
        return M[:, nm.index(nombre), :R, m].mean(axis=1)

    def puntual(nombre, m, R):
        P = series[nombre]
        f = (average_precision_score, roc_auc_score, recall_topk)[m]
        return np.mean([f(y, P[r]) for r in range(R)])

    comps = [  # (modelo, referencia, grupo)
        ("LR|con", "B1|", "con gpa"), ("LR|con", "B2|", "con gpa"), ("LR|con", "B4|", "con gpa"),
        ("B4|", "B2|", "con gpa"), ("RF|con", "LR|con", "con gpa"), ("XGB|con", "LR|con", "con gpa"),
        ("LGBM|con", "LR|con", "con gpa"), ("HGB|con", "LR|con", "con gpa"), ("Arbol3|con", "LR|con", "con gpa"),
        ("XGBaf|con", "LR|con", "con gpa (afinados, 1 rep.)"), ("LGBMaf|con", "LR|con", "con gpa (afinados, 1 rep.)"),
        ("RFaf|con", "LR|con", "con gpa (afinados, 1 rep.)"), ("LRaf|con", "LR|con", "con gpa (afinados, 1 rep.)"),
        ("LR|sin", "B1|", "sin gpa"), ("LR|sin", "B5|", "sin gpa"), ("RF|sin", "LR|sin", "sin gpa"),
        ("XGB|sin", "LR|sin", "sin gpa"), ("LGBM|sin", "LR|sin", "sin gpa"),
        ("XGBaf|sin", "LR|sin", "sin gpa (afinados, 1 rep.)"), ("LGBMaf|sin", "LR|sin", "sin gpa (afinados, 1 rep.)"),
        ("LR|con", "LR|sin", "efecto de gpa"), ("B4|", "B5|", "efecto de gpa"),
    ]
    # los benchmarks se guardan con clave "B1" etc.: normaliza nombres
    def n(x):
        return x.rstrip("|")

    m_total = len(comps)
    alfa_adj = 0.05 / m_total
    filas = []
    for a, b, grupo in comps:
        Ra, Rb = series[n(a)].shape[0], series[n(b)].shape[0]
        R = min(Ra, Rb)
        for m, mname in enumerate(["PR-AUC", "AUC", "Recall@20%"]):
            dif = serie(n(a), m, R) - serie(n(b), m, R)
            est = puntual(n(a), m, R) - puntual(n(b), m, R)
            lo, hi = np.percentile(dif, [2.5, 97.5])
            lo2, hi2 = np.percentile(dif, [100 * alfa_adj / 2, 100 * (1 - alfa_adj / 2)])
            if lo > 0:
                ver = "MEJOR (IC95 > 0)"
            elif hi < 0:
                ver = "PEOR (IC95 < 0)"
            else:
                ver = "sin diferencia demostrable"
            filas.append({"grupo": grupo, "comparación (A − B)": f"{n(a)} − {n(b)}", "métrica": mname,
                          "A − B": est, "IC95_inf": lo, "IC95_sup": hi,
                          f"IC_Bonf_inf": lo2, "IC_Bonf_sup": hi2, "veredicto": ver,
                          "P(A>B)": (dif > 0).mean()})
    T = pd.DataFrame(filas)
    T.to_csv(RAIZ / "reports" / "tablas" / "comparacion_bootstrap.csv", index=False)

    print(f"Bootstrap pareado: {B} remuestras de ALUMNOS (n={len(d)}), semilla {S}. Diferencia = A − B. "
          f"{m_total} comparaciones: IC ajustado (Bonferroni) al nivel {100 * (1 - alfa_adj):.2f} %.")
    print("Métrica agrupada sobre los 3.200 alumnos con predicciones fuera de fold (promedio de repeticiones). "
          "Bootstrap por GRUPOS: no posible (no hay colegio).\n")
    print("Puntos de referencia (PR-AUC agrupada fuera de fold; prevalencia 0,248):")
    for k in nm:
        if k.endswith("|con") or k.endswith("|sin") or k.startswith("B"):
            if k.startswith(("LR|", "B", "XGB|", "LGBM|", "RF|", "XGBaf", "LGBMaf", "LRaf")):
                print(f"  {k:12} PR-AUC {puntual(k, 0, series[k].shape[0]):.4f}  AUC {puntual(k, 1, series[k].shape[0]):.4f}")
    for g, tab in T.groupby("grupo", sort=False):
        print(f"\n=== {g}")
        print(tab.drop(columns="grupo").to_string(index=False))


if __name__ == "__main__":
    main()
