"""Fase 9 — Afinado ANIDADO con Optuna. Solo dev.

Externo: los folds 0–4 de src/validacion.py (los mismos de benchmarks y Fase 8, repetición 0).
Interno: StratifiedKFold(3) dentro del train de cada fold externo (semilla fija).
Búsqueda: Optuna TPE (semilla fija), 30 pruebas, MedianPruner, objetivo = PR-AUC interno.
Modelos: LR, RandomForest, XGBoost, LightGBM, cada uno CON y SIN gpa.
El fold externo de prueba NUNCA se ve durante la búsqueda. Tras buscar, se reajusta con los mejores
hiperparámetros sobre todo el train externo y se evalúa en el fold externo.
Salidas: reports/tablas/afinado_*.csv/json, reports/oof/fase9_oof.npz, MLflow en ./mlflow.db (SQLite)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

S = V.SEMILLA
N_TRIALS = 30
N_OUTER = 5
TOPK = (0.10, 0.20, 0.30)
pd.options.display.width = 250
pd.options.display.float_format = "{:,.3f}".format


def espacio(nombre, t):
    """Espacios acotados y razonables por modelo."""
    if nombre == "LR":
        return dict(C=t.suggest_float("C", 1e-4, 1e2, log=True), penalty=t.suggest_categorical("penalty", ["l2", "l1"]))
    if nombre == "RandomForest":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 500, step=100),
                    max_depth=t.suggest_int("max_depth", 2, 8),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 100, log=True),
                    max_features=t.suggest_categorical("max_features", ["sqrt", "log2", 0.5]))
    if nombre == "XGBoost":
        return dict(n_estimators=t.suggest_int("n_estimators", 50, 400),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    max_depth=t.suggest_int("max_depth", 1, 4),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 50, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1, 100, log=True))
    if nombre == "LightGBM":
        return dict(n_estimators=t.suggest_int("n_estimators", 50, 400),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=t.suggest_int("num_leaves", 2, 16),
                    min_child_samples=t.suggest_int("min_child_samples", 20, 200, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True))
    raise ValueError(nombre)


def estimador(nombre, p):
    if nombre == "LR":
        # CORREGIDO 2026-12-09: liblinear penalizaba el intercepto (probabilidades infladas con C pequeño).
        return LogisticRegression(C=p["C"], penalty=p["penalty"], solver="lbfgs" if p["penalty"] == "l2" else "saga", max_iter=5000), True
    if nombre == "RandomForest":
        return RandomForestClassifier(**p, n_jobs=1, random_state=S), False
    if nombre == "XGBoost":
        return XGBClassifier(**p, eval_metric="logloss", n_jobs=1, random_state=S, tree_method="hist"), False
    return LGBMClassifier(**p, subsample_freq=1, n_jobs=1, random_state=S, verbose=-1), False


def topk(y, s, frac, rng):
    n = len(y)
    sel = np.lexsort((rng.random(n), -s))[:int(round(frac * n))]
    pr = y[sel].mean()
    return pr, y[sel].sum() / y.sum(), pr / y.mean()


def tarea(i, tr, te, nombre, sin_gpa, X, y):
    warnings.simplefilter("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xtr, ytr = X.iloc[tr], y[tr]
    interno = list(StratifiedKFold(3, shuffle=True, random_state=S + i).split(Xtr, ytr))

    def objetivo(t):
        p = espacio(nombre, t)
        est, esc = estimador(nombre, p)
        scores = []
        for k, (a, b) in enumerate(interno):
            m = preproc.construir(est, escalar=esc, sin_gpa=sin_gpa).fit(Xtr.iloc[a], ytr[a])
            scores.append(average_precision_score(ytr[b], m.predict_proba(Xtr.iloc[b])[:, 1]))
            t.report(float(np.mean(scores)), k)
            if t.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    est_seed = S + i * 7 + (0 if not sin_gpa else 1)
    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=est_seed),
                                  pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    estudio.optimize(objetivo, n_trials=N_TRIALS, n_jobs=1)
    mejor = estudio.best_params
    est, esc = estimador(nombre, {k: v for k, v in mejor.items()})
    m = preproc.construir(est, escalar=esc, sin_gpa=sin_gpa).fit(Xtr, ytr)
    p = m.predict_proba(X.iloc[te])[:, 1]
    rng = np.random.default_rng(S + i)
    f = {"fold": i, "modelo": nombre, "variante": "sin_gpa" if sin_gpa else "con_gpa",
         "PR_AUC_externo": average_precision_score(y[te], p), "AUC_externo": roc_auc_score(y[te], p),
         "Brier": brier_score_loss(y[te], p), "PR_AUC_interno_mejor": estudio.best_value,
         "pruebas_podadas": sum(t.state == optuna.trial.TrialState.PRUNED for t in estudio.trials)}
    for fr in TOPK:
        pr, rc, lf = topk(y[te], p, fr, rng)
        f[f"prec@{int(fr * 100)}"], f[f"rec@{int(fr * 100)}"], f[f"lift@{int(fr * 100)}"] = pr, rc, lf
    return f, mejor, (nombre, f["variante"], te, p)


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    folds = [(i, tr, te) for i, tr, te in V.folds(d) if i < N_OUTER]
    modelos = ["LR", "RandomForest", "XGBoost", "LightGBM"]
    tareas = [(i, tr, te, n, sg) for n in modelos for sg in (False, True) for i, tr, te in folds]
    res = Parallel(n_jobs=8)(delayed(tarea)(i, tr, te, n, sg, X, y) for i, tr, te, n, sg in tareas)

    F = pd.DataFrame([r[0] for r in res])
    HP = [{"fold": r[0]["fold"], "modelo": r[0]["modelo"], "variante": r[0]["variante"], **r[1]} for r in res]
    (RAIZ / "reports" / "tablas").mkdir(parents=True, exist_ok=True)
    (RAIZ / "reports" / "oof").mkdir(parents=True, exist_ok=True)
    F.to_csv(RAIZ / "reports" / "tablas" / "afinado_folds.csv", index=False)
    (RAIZ / "reports" / "tablas" / "afinado_hiperparametros.json").write_text(
        json.dumps(HP, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    oof = {}
    for nombre, var, te, p in (r[2] for r in res):
        oof.setdefault(f"{nombre}|{var}", np.full(len(d), np.nan))[te] = p
    np.savez_compressed(RAIZ / "reports" / "oof" / "fase9_oof.npz", ids=d["id"].to_numpy(), y=y, **oof)

    # ---- comparación contra lo SIN afinar y contra benchmarks, mismos folds 0–4
    sin = pd.read_csv(RAIZ / "reports" / "tablas" / "algoritmos_folds.csv")
    sin = sin[sin.fold < N_OUTER].rename(columns={"PR_AUC": "PR_AUC_sin_afinar"})
    bm = pd.read_csv(RAIZ / "reports" / "tablas" / "benchmarks_folds.csv")
    bm = bm[bm.fold < N_OUTER]
    M = F.merge(sin[["fold", "modelo", "variante", "PR_AUC_sin_afinar"]], on=["fold", "modelo", "variante"])
    print(f"Afinado anidado: externo = folds 0–{N_OUTER - 1} (los mismos de benchmarks y Fase 8); interno 3 folds; "
          f"Optuna TPE {N_TRIALS} pruebas, MedianPruner, semilla {S}.\n")
    for var, bnom in [("con_gpa", "B4 regresión 3 vars (con gpa)"), ("sin_gpa", "B5 regresión 2 vars (sin gpa)")]:
        b = bm[bm.modelo == bnom].set_index("fold")["PR_AUC"]
        print(f"=== {var.upper()}  (benchmark {bnom}: PR-AUC {b.mean():.3f} ± {b.std():.3f} en estos 5 folds; tasa base 0,248)")
        filas = []
        for n in modelos:
            g = M[(M.variante == var) & (M.modelo == n)].set_index("fold")
            dd = g["PR_AUC_externo"] - g["PR_AUC_sin_afinar"]
            db = g["PR_AUC_externo"] - b
            filas.append({"modelo": n,
                          "PR_AUC afinado (externo)": f"{g.PR_AUC_externo.mean():.3f} ± {g.PR_AUC_externo.std():.3f}",
                          "AUC": f"{g.AUC_externo.mean():.3f}", "Brier": f"{g.Brier.mean():.3f}",
                          "lift@10": f"{g['lift@10'].mean():.2f}", "lift@20": f"{g['lift@20'].mean():.2f}",
                          "interno−externo (optimismo)": f"{(g.PR_AUC_interno_mejor - g.PR_AUC_externo).mean():+.3f}",
                          "Δ vs sin afinar": f"{dd.mean():+.4f} ± {dd.std():.4f}",
                          "Δ vs benchmark": f"{db.mean():+.4f} ± {db.std():.4f}"})
        print(pd.DataFrame(filas).set_index("modelo").to_string(), "\n")

    print("=== Estabilidad de hiperparámetros elegidos por fold externo (CON gpa) ===")
    H = pd.DataFrame(HP)
    for n in modelos:
        h = H[(H.modelo == n) & (H.variante == "con_gpa")].drop(columns=["modelo", "variante"]).dropna(axis=1, how="all")
        print(f"\n{n}:")
        print(h.set_index("fold").to_string(float_format=lambda v: f"{v:.4g}"))
    print("\n=== Resumen de estabilidad: coeficiente de variación (sd/media) de los hiperparámetros numéricos, CON gpa ===")
    for n in modelos:
        h = H[(H.modelo == n) & (H.variante == "con_gpa")].drop(columns=["fold", "modelo", "variante"]).dropna(axis=1, how="all")
        num = h.select_dtypes("number")
        cv = (num.std() / num.mean().abs()).round(2)
        cat = [c for c in h.columns if c not in num.columns]
        print(f"  {n:13} " + ", ".join(f"{c}={v}" for c, v in cv.items())
              + (f" | categóricos: " + ", ".join(f"{c}={h[c].tolist()}" for c in cat) if cat else ""))

    # ---- registro en MLflow (local, ./mlruns)
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
        mlflow.set_experiment("fase9_afinado_anidado")
        for (n, var), g in F.groupby(["modelo", "variante"]):
            with mlflow.start_run(run_name=f"{n}|{var}"):
                mlflow.log_params({"semilla": S, "n_pruebas": N_TRIALS, "externo": f"folds 0-{N_OUTER - 1}",
                                   "interno": "StratifiedKFold(3)", "sha256_preproc": preproc.sha256_preproc()[:16]})
                mlflow.log_metrics({"PR_AUC_externo_media": g.PR_AUC_externo.mean(), "PR_AUC_externo_sd": g.PR_AUC_externo.std(),
                                    "AUC_externo_media": g.AUC_externo.mean(), "Brier_media": g.Brier.mean()})
        print("\nRegistrado en MLflow: ./mlflow.db (experimento fase9_afinado_anidado)")
    except Exception as e:  # el registro no debe tumbar la evidencia
        print("\nMLflow no registró:", type(e).__name__, e)


if __name__ == "__main__":
    main()
