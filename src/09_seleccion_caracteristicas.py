"""Fase 11 (a) — Interpretación y SELECCIÓN de características, todo dentro del Pipeline y por fold. Solo dev.

Candidatos (regresión logística C=1, mismos 25 folds):
  Completo (8) | Top-k manual por orden de importancia (3..7) | SelectKBest ANOVA (k=3..6, DENTRO del fold)
  RFECV con LR (DENTRO del fold) | SelectFromModel con Random Forest (DENTRO del fold) | L1 (DENTRO del fold)
Los "Top-k manual" usan un orden decidido con el EDA/ablación de la Fase 4 sobre dev: levemente optimista; se declara.
Interpretación: coeficientes estandarizados (estabilidad en 25 folds), permutación por fold, importancia del bosque, ANOVA, árbol legible.
Salidas: reports/tablas/seleccion_*.csv, reports/oof/fase11_seleccion_oof.npz
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectFromModel, SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

S = V.SEMILLA
ORDEN = ["gpa", "family_income", "failed_courses", "study_hours", "scholarship", "attendance", "activities", "library_use"]
CON_NULOS = set(preproc.CON_NULOS)
pd.options.display.width = 250
pd.options.display.float_format = "{:,.4f}".format
B = 2000


def lr():
    return LogisticRegression(C=1.0, max_iter=2000)


def subconjunto(cols):
    keep = list(cols) + [f"missingindicator_{c}" for c in cols if c in CON_NULOS]
    return ColumnTransformer([("k", "passthrough", keep)], remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")


def construir(nombre):
    base = preproc.construir(lr(), escalar=True)  # limpieza -> prep -> LR (completo)
    pasos = list(base.steps[:2])
    if nombre == "Completo(8)":
        return base
    if nombre.startswith("Top"):
        k = int(nombre.split("-")[1].split("(")[0])
        return Pipeline(pasos + [("sel", subconjunto(ORDEN[:k])), ("modelo", lr())])
    if nombre.startswith("ANOVA"):
        k = int(nombre.split("k=")[1].rstrip(")"))
        return Pipeline(pasos + [("sel", SelectKBest(f_classif, k=k)), ("modelo", lr())])
    if nombre == "RFECV(LR)":
        return Pipeline(pasos + [("sel", RFECV(lr(), step=1, cv=3, scoring="average_precision", min_features_to_select=2)),
                                 ("modelo", lr())])
    if nombre == "SFM(RandomForest)":
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_depth=4, n_jobs=1, random_state=S)
        return Pipeline(pasos + [("sel", SelectFromModel(rf, threshold="median")), ("modelo", lr())])
    if nombre == "L1(C=0,05)":
        return Pipeline(pasos + [("sel", SelectFromModel(LogisticRegression(penalty="l1", C=0.05, solver="liblinear"))),
                                 ("modelo", lr())])
    raise ValueError(nombre)


NOMBRES = ["Completo(8)"] + [f"Top-{k}({k} vars)" for k in (3, 4, 5, 6, 7)] + [f"ANOVA(k={k})" for k in (3, 4, 5, 6)] + \
          ["RFECV(LR)", "SFM(RandomForest)", "L1(C=0,05)"]


def un_fold(nombre, i, tr, te, X, y):
    warnings.simplefilter("ignore")
    m = construir(nombre).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    cols = list(m[:2].get_feature_names_out())
    if "sel" in m.named_steps and hasattr(m.named_steps["sel"], "get_support"):
        usados = [c for c, s in zip(cols, m.named_steps["sel"].get_support()) if s]
    elif "sel" in m.named_steps:
        usados = list(m.named_steps["sel"].get_feature_names_out())
    else:
        usados = cols
    return nombre, i, te, p, usados


def metrica_boot(P, idx, y, f):
    return np.mean([f(y[idx], P[r, idx]) for r in range(P.shape[0])])


def lote(idxs, OOF, y):
    warnings.simplefilter("ignore")
    return np.array([[[metrica_boot(P, idx, y, f) for f in (average_precision_score, roc_auc_score)] for P in OOF.values()]
                     for idx in idxs])


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    folds = list(V.folds(d))
    res = Parallel(n_jobs=8)(delayed(un_fold)(n, i, tr, te, X, y) for n in NOMBRES for i, tr, te in folds)
    OOF = {n: np.full((V.N_REPEATS, len(d)), np.nan) for n in NOMBRES}
    usados = {n: [] for n in NOMBRES}
    pf = {n: [] for n in NOMBRES}
    for n, i, te, p, u in res:
        OOF[n][i // V.N_SPLITS, te] = p
        usados[n].append(u)
        pf[n].append(average_precision_score(y[te], p))
    np.savez_compressed(RAIZ / "reports" / "oof" / "fase11_seleccion_oof.npz", ids=d["id"].to_numpy(), y=y, **{k.replace("|", "_"): v for k, v in OOF.items()})

    # ----- bootstrap pareado vs Completo
    rng = np.random.default_rng(S)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    M = np.concatenate(Parallel(n_jobs=8)(delayed(lote)(t, OOF, y) for t in np.array_split(idx, 16)))  # (B, modelos, 2)
    j0 = NOMBRES.index("Completo(8)")
    filas = []
    for j, n in enumerate(NOMBRES):
        nvars = np.mean([len([c for c in u if not c.startswith("missingindicator")]) for u in usados[n]])
        pr, au = (np.mean([average_precision_score(y, OOF[n][r]) for r in range(5)]),
                  np.mean([roc_auc_score(y, OOF[n][r]) for r in range(5)]))
        dif = M[:, j, 0] - M[:, j0, 0]
        dau = M[:, j, 1] - M[:, j0, 1]
        lo, hi = np.percentile(dif, [2.5, 97.5])
        alo, ahi = np.percentile(dau, [2.5, 97.5])
        filas.append({"candidato": n, "vars_medias": nvars, "PR_AUC": pr, "AUC": au,
                      "ΔPR vs Completo": pr - np.mean([average_precision_score(y, OOF[NOMBRES[j0]][r]) for r in range(5)]),
                      "IC95_PR_inf": lo, "IC95_PR_sup": hi, "ΔAUC_IC_inf": alo, "ΔAUC_IC_sup": ahi,
                      "veredicto_PR": "EMPEORA demostrable" if hi < 0 else ("MEJORA demostrable" if lo > 0 else "sin diferencia demostrable")})
    T = pd.DataFrame(filas).set_index("candidato")
    T.to_csv(RAIZ / "reports" / "tablas" / "seleccion_candidatos.csv")
    print("=== Candidatos de selección (LR C=1; métricas agrupadas fuera de fold; bootstrap pareado 2.000 vs Completo) ===")
    print(T.to_string())
    print("\nRegla: se queda con un subconjunto solo si NO empeora con IC95 (su IC de ΔPR-AUC no queda enteramente < 0) y es más simple.")
    print("\n=== Variables elegidas dentro de cada fold (frecuencia en 25 folds) ===")
    for n in ["ANOVA(k=3)", "ANOVA(k=4)", "ANOVA(k=5)", "RFECV(LR)", "SFM(RandomForest)", "L1(C=0,05)"]:
        cnt = pd.Series([c for u in usados[n] for c in u if not c.startswith("missingindicator")]).value_counts()
        print(f"  {n:20}", ", ".join(f"{k}:{v}" for k, v in cnt.items()))

    # ----- interpretación del modelo completo
    print("\n=== Interpretación (modelo completo, LR C=1) ===")
    full = construir("Completo(8)").fit(X, y)
    nombres = list(full[:2].get_feature_names_out())
    coef = pd.Series(full.named_steps["modelo"].coef_[0], index=nombres)
    coefs_f = []
    for i, tr, te in folds:
        warnings.simplefilter("ignore")
        coefs_f.append(construir("Completo(8)").fit(X.iloc[tr], y[tr]).named_steps["modelo"].coef_[0])
    cf = pd.DataFrame(coefs_f, columns=nombres)
    imp_perm = {}
    for i, tr, te in folds:
        m = construir("Completo(8)").fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="average_precision", n_repeats=10, random_state=S)
        for c, v in zip(X.columns, r.importances_mean):
            imp_perm.setdefault(c, []).append(v)
    perm = pd.DataFrame(imp_perm)
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_depth=4, n_jobs=-1, random_state=S).fit(
        full[:2].transform(X), y)
    imp_rf = pd.Series(rf.feature_importances_, index=nombres)
    f_an, _ = f_classif(full[:2].transform(X), y)
    anova = pd.Series(f_an, index=nombres)
    tab = pd.DataFrame({
        "coef_std": coef, "coef_media_25f": cf.mean(), "coef_sd": cf.std(), "%folds_signo_igual": (np.sign(cf) == np.sign(coef)).mean() * 100,
        "importancia_RF": imp_rf, "ANOVA_F": anova})
    tab["permutación(ΔPR-AUC al barajar)"] = pd.Series({c: perm[c].mean() for c in X.columns})
    tab["perm_sd"] = pd.Series({c: perm[c].std() for c in X.columns})
    tab["%folds_barajar_MEJORA"] = pd.Series({c: (perm[c] < 0).mean() * 100 for c in X.columns})
    print(tab.sort_values("coef_std", key=abs, ascending=False).to_string())
    tab.to_csv(RAIZ / "reports" / "tablas" / "interpretacion.csv")
    base = [c for c in X.columns]
    rk = pd.DataFrame({"|coef|": tab.loc[base, "coef_std"].abs(), "permutación": tab.loc[base, "permutación(ΔPR-AUC al barajar)"],
                       "RF": tab.loc[base, "importancia_RF"], "ANOVA": tab.loc[base, "ANOVA_F"]})
    print("\nConcordancia de rankings entre técnicas (Spearman, 8 variables):")
    print(rk.corr(method="spearman").round(2).to_string())

    print("\n=== Árbol legible (profundidad 3, descriptivo sobre todo dev; variables en unidades estandarizadas) ===")
    Z = full[:2].transform(X)
    arbol = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=S).fit(Z, y)
    print(export_text(arbol, feature_names=list(Z.columns), decimals=2))


if __name__ == "__main__":
    main()
