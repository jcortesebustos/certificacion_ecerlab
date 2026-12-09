"""Fase 8 (supervisado) — 6 algoritmos en los MISMOS 25 folds, CON y SIN gpa. Solo dev.

Hiperparámetros SIN afinar (el afinado anidado es la Fase 9); se declaran abajo.
Sin class_weight (se reportan probabilidades). Todo dentro del Pipeline de src/preproc.py.
Salidas: reports/tablas/algoritmos_folds.csv, algoritmos_resumen.csv, curvas_aprendizaje.csv,
         reports/oof/fase8_oof.npz (probabilidades fuera de fold, para la Fase 10),
         reports/figuras/06_curvas_aprendizaje.png, 07_curvas_perdida.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

S = V.SEMILLA
pd.options.display.width = 250
pd.options.display.float_format = "{:,.3f}".format

# nombre -> (fábrica del estimador, ¿escalar?)
MODELOS = {
    "LR": (lambda: LogisticRegression(C=1.0, max_iter=2000), True),
    "Arbol_prof3": (lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=S), False),
    "RandomForest": (lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                                   n_jobs=1, random_state=S), False),
    "HistGB": (lambda: HistGradientBoostingClassifier(random_state=S), False),
    "XGBoost": (lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                      colsample_bytree=0.8, eval_metric="logloss", n_jobs=1,
                                      random_state=S, tree_method="hist"), False),
    "LightGBM": (lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=8, min_child_samples=30,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1,
                                        random_state=S, verbose=-1), False),
}
TOPK = (0.10, 0.20, 0.30)


def pipeline(nombre, sin_gpa):
    fab, esc = MODELOS[nombre]
    return preproc.construir(fab(), escalar=esc, sin_gpa=sin_gpa)


def topk(y, s, frac, rng):
    n = len(y)
    k = int(round(frac * n))
    sel = np.lexsort((rng.random(n), -s))[:k]
    pr = y[sel].mean()
    return pr, y[sel].sum() / y.sum(), pr / y.mean()


def un_fold(i, tr, te, nombre, sin_gpa, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pipeline(nombre, sin_gpa).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        ptr = m.predict_proba(X.iloc[tr])[:, 1]
    rng = np.random.default_rng(S + i)
    f = {"fold": i, "modelo": nombre, "variante": "sin_gpa" if sin_gpa else "con_gpa",
         "PR_AUC": average_precision_score(y[te], p), "AUC": roc_auc_score(y[te], p),
         "Brier": brier_score_loss(y[te], p),
         "PR_AUC_train": average_precision_score(y[tr], ptr), "AUC_train": roc_auc_score(y[tr], ptr)}
    for fr in TOPK:
        pr, rc, lf = topk(y[te], p, fr, rng)
        f[f"prec@{int(fr * 100)}"], f[f"rec@{int(fr * 100)}"], f[f"lift@{int(fr * 100)}"] = pr, rc, lf
    return f, (nombre, f["variante"], i, te, p)


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    folds = list(V.folds(d))
    tareas = [(i, tr, te, n, sg) for n in MODELOS for sg in (False, True) for i, tr, te in folds]
    res = Parallel(n_jobs=8)(delayed(un_fold)(i, tr, te, n, sg, X, y) for i, tr, te, n, sg in tareas)
    F = pd.DataFrame([r[0] for r in res])
    (RAIZ / "reports" / "tablas").mkdir(parents=True, exist_ok=True)
    (RAIZ / "reports" / "oof").mkdir(parents=True, exist_ok=True)
    (RAIZ / "reports" / "figuras").mkdir(parents=True, exist_ok=True)
    F.to_csv(RAIZ / "reports" / "tablas" / "algoritmos_folds.csv", index=False)

    # probabilidades fuera de fold: (repeticiones, n) por modelo/variante
    oof = {}
    for nombre, var, i, te, p in (r[1] for r in res):
        oof.setdefault(f"{nombre}|{var}", np.full((V.N_REPEATS, len(d)), np.nan))[i // V.N_SPLITS, te] = p
    np.savez_compressed(RAIZ / "reports" / "oof" / "fase8_oof.npz", ids=d["id"].to_numpy(), y=y, **oof)

    print(f"Folds: {F.fold.nunique()} (mismos que los benchmarks). Hiperparámetros SIN afinar (Fase 9).")
    cols = ["PR_AUC", "AUC", "Brier", "PR_AUC_train", "prec@10", "rec@10", "lift@10", "lift@20", "lift@30"]
    for var in ("con_gpa", "sin_gpa"):
        g = F[F.variante == var].groupby("modelo")[cols].agg(["mean", "std"])
        t = pd.DataFrame({c: g[c]["mean"].map("{:.3f}".format) + " ± " + g[c]["std"].map("{:.3f}".format) for c in cols})
        t["brecha_train_val"] = (g["PR_AUC_train"]["mean"] - g["PR_AUC"]["mean"]).map("{:.3f}".format)
        ref = {"con_gpa": "B4 regresión 3 vars = 0,457 ± 0,035; B2 regla gpa = 0,391; tasa base = 0,248",
               "sin_gpa": "B5 regresión 2 vars = 0,360 ± 0,030; tasa base = 0,248"}[var]
        print(f"\n=== {var.upper()} (media ± sd, 25 folds)  | benchmarks: {ref}")
        print(t.sort_values("PR_AUC", ascending=False).to_string())
        g.to_csv(RAIZ / "reports" / "tablas" / f"algoritmos_resumen_{var}.csv")

    print("\nDiferencia PAREADA de PR-AUC contra LR (modelo − LR), media ± sd, % de folds que mejoran:")
    w = F.pivot_table(index=["variante", "fold"], columns="modelo", values="PR_AUC")
    for var in ("con_gpa", "sin_gpa"):
        for m in MODELOS:
            if m == "LR":
                continue
            dd = w.loc[var][m] - w.loc[var]["LR"]
            print(f"  {var:8} {m:13} − LR: {dd.mean():+.4f} ± {dd.std():.4f}  ({100 * (dd > 0).mean():.0f} %)")
    print("\nEfecto de quitar gpa (sin − con), PR-AUC por modelo:")
    for m in MODELOS:
        dd = w.loc["sin_gpa"][m] - w.loc["con_gpa"][m]
        print(f"  {m:13} {dd.mean():+.4f} ± {dd.std():.4f}")

    # --------- curvas de aprendizaje (train vs validación, PR-AUC, con gpa)
    print("\nCurvas de aprendizaje (PR-AUC, CV 5, tamaños 20–100 % del train):")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    filas = []
    tam = np.linspace(0.2, 1.0, 5)
    for a, nombre in zip(ax.ravel(), MODELOS):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n, tr, va = learning_curve(pipeline(nombre, False), X, y, train_sizes=tam,
                                       cv=StratifiedKFold(5, shuffle=True, random_state=S),
                                       scoring="average_precision", n_jobs=8)[:3]
        for k in range(len(n)):
            filas.append({"modelo": nombre, "n_train": int(n[k]), "PR_AUC_train": tr[k].mean(), "PR_AUC_val": va[k].mean()})
        a.plot(n, tr.mean(1), "o-", label="train"); a.plot(n, va.mean(1), "o-", label="validación")
        a.fill_between(n, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.15)
        a.axhline(y.mean(), ls="--", c="gray", lw=1)
        a.set_title(f"{nombre}  (brecha final {tr[-1].mean() - va[-1].mean():.2f})"); a.set_xlabel("alumnos de entrenamiento")
        a.set_ylabel("PR-AUC"); a.legend()
        print(f"  {nombre:13} train {tr[-1].mean():.3f} | val {va[-1].mean():.3f} | brecha {tr[-1].mean() - va[-1].mean():.3f}"
              f" | val con 20 %: {va[0].mean():.3f}")
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "06_curvas_aprendizaje.png", dpi=110); plt.close()
    pd.DataFrame(filas).to_csv(RAIZ / "reports" / "tablas" / "curvas_aprendizaje.csv", index=False)

    # --------- curvas de pérdida por iteración (boosting), split interno de dev
    print("\nCurvas de pérdida por iteración (logloss; split 80/20 interno de dev):")
    a_, b_, ya, yb = train_test_split(d, d[V.TARGET], test_size=0.2, stratify=d[V.TARGET], random_state=S)
    prep = preproc.construir(LogisticRegression(), True)[:-1].fit(a_, ya)  # misma limpieza/imputación, solo train
    Za, Zb = prep.transform(a_), prep.transform(b_)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, (nombre, est) in zip(ax, [("XGBoost", MODELOS["XGBoost"][0]().set_params(n_estimators=600)),
                                    ("LightGBM", MODELOS["LightGBM"][0]().set_params(n_estimators=600))]):
        if nombre == "XGBoost":
            est.fit(Za, ya, eval_set=[(Za, ya), (Zb, yb)], verbose=False)
            h = est.evals_result(); tr_l, va_l = h["validation_0"]["logloss"], h["validation_1"]["logloss"]
        else:
            est.fit(Za, ya, eval_set=[(Za, ya), (Zb, yb)], eval_metric="logloss")
            h = est.evals_result_; tr_l, va_l = h["training"]["binary_logloss"], h["valid_1"]["binary_logloss"]
        mejor = int(np.argmin(va_l)) + 1
        a.plot(tr_l, label="train"); a.plot(va_l, label="validación")
        a.axvline(mejor, ls="--", c="gray"); a.set_title(f"{nombre}: mínimo validación en iteración {mejor}")
        a.set_xlabel("iteración"); a.set_ylabel("logloss"); a.legend()
        print(f"  {nombre:9} logloss val mínimo {min(va_l):.4f} en iteración {mejor} de 600; "
              f"al final: train {tr_l[-1]:.4f} / val {va_l[-1]:.4f}")
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "07_curvas_perdida.png", dpi=110); plt.close()
    print("  (referencia: logloss de la tasa base =",
          f"{-(yb.mean() * np.log(ya.mean()) + (1 - yb.mean()) * np.log(1 - ya.mean())):.4f})")


if __name__ == "__main__":
    main()
