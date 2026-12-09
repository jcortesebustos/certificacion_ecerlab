"""Fase 11 (b) — Calibración, cortes top-k, matriz de confusión, curvas y EQUIDAD por tramos de ingreso y beca. Solo dev.

Modelos (regresión logística C=1, mismos 25 folds):
  M1 "6 vars con gpa"  = gpa, family_income, failed_courses, study_hours, scholarship, attendance  (propuesta de la selección)
  M2 "5 vars sin gpa"  = lo mismo sin gpa (variante de sensibilidad aprobada)
  M3 "5 vars sin ingreso (con gpa)" = M1 sin family_income (prueba de equidad: ¿qué pasa al sacar el ingreso?)
No hay atributos sensibles (género, colegio): la equidad se mide por TRAMOS DE INGRESO (quintiles de dev) y por BECA.
En la equidad se usa, por alumno, el promedio de sus 5 predicciones fuera de fold.
Salidas: reports/tablas/calibracion_*.csv, umbrales.csv, equidad_*.csv; reports/figuras/10_*.png, 11_*.png
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

spec = importlib.util.spec_from_file_location("sel", RAIZ / "src" / "09_seleccion_caracteristicas.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)

S = V.SEMILLA
B = 2000
MODELOS = {
    "M1 (6 vars, con gpa)": ["gpa", "family_income", "failed_courses", "study_hours", "scholarship", "attendance"],
    "M2 (5 vars, sin gpa)": ["family_income", "failed_courses", "study_hours", "scholarship", "attendance"],
    "M3 (5 vars, sin ingreso)": ["gpa", "failed_courses", "study_hours", "scholarship", "attendance"],
}
pd.options.display.width = 250
pd.options.display.float_format = "{:,.4f}".format


def pipe(cols, metodo=None):
    base = preproc.construir(LogisticRegression(C=1.0, max_iter=2000), escalar=True)
    modelo = LogisticRegression(C=1.0, max_iter=2000)
    if metodo:
        modelo = CalibratedClassifierCV(modelo, method=metodo, cv=3)
    return Pipeline(list(base.steps[:2]) + [("sel", sel.subconjunto(cols)), ("modelo", modelo)])


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    return float((g.size() / len(y) * (g["p"].mean() - g["y"].mean()).abs()).sum())


def un_fold(nombre, cols, metodo, i, tr, te, X, y):
    warnings.simplefilter("ignore")
    m = pipe(cols, metodo).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    return nombre, metodo, i, te, p, brier_score_loss(y[te], p), ece(y[te], p), average_precision_score(y[te], p)


def topk_tabla(y, s, fracs=(0.05, 0.10, 0.20, 0.30)):
    n = len(y)
    filas = []
    orden = np.argsort(-s, kind="stable")
    for fr in fracs:
        k = int(round(fr * n))
        sel_ = orden[:k]
        tp = y[sel_].sum()
        filas.append({"corte_top": f"{int(fr * 100)} %", "umbral_prob": s[orden[k - 1]], "marcados_x1000": 1000 * k / n,
                      "VP_x1000": 1000 * tp / n, "FP_x1000": 1000 * (k - tp) / n, "FN_x1000": 1000 * (y.sum() - tp) / n,
                      "VN_x1000": 1000 * ((n - k) - (y.sum() - tp)) / n, "precisión": tp / k, "recall": tp / y.sum(),
                      "lift": (tp / k) / y.mean()})
    return pd.DataFrame(filas).set_index("corte_top")


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    folds = list(V.folds(d))
    res = Parallel(n_jobs=8)(delayed(un_fold)(n, c, None, i, tr, te, X, y) for n, c in MODELOS.items() for i, tr, te in folds)
    OOF = {n: np.full((V.N_REPEATS, len(d)), np.nan) for n in MODELOS}
    for n, _, i, te, p, *_ in res:
        OOF[n][i // V.N_SPLITS, te] = p
    np.savez_compressed(RAIZ / "reports" / "oof" / "fase11_modelos_oof.npz", ids=d["id"].to_numpy(), y=y,
                        **{k[:2]: v for k, v in OOF.items()})
    prev = y.mean()
    (RAIZ / "reports" / "figuras").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------- 1. rendimiento
    print("=== 1. Rendimiento fuera de fold (agrupado, promedio de 5 repeticiones) ===")
    for n in MODELOS:
        pr = np.mean([average_precision_score(y, OOF[n][r]) for r in range(5)])
        au = np.mean([roc_auc_score(y, OOF[n][r]) for r in range(5)])
        br = np.mean([brier_score_loss(y, OOF[n][r]) for r in range(5)])
        print(f"  {n:28} PR-AUC {pr:.4f} (lift {pr / prev:.2f})  AUC {au:.4f}  Brier {br:.4f}  [Brier de la tasa base: {prev * (1 - prev):.4f}]")

    # ---------------------------------------------------- 2. calibración
    print("\n=== 2. Calibración (probabilidad predicha vs real, por deciles) ===")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, n in zip(ax, ["M1 (6 vars, con gpa)", "M2 (5 vars, sin gpa)"]):
        p = OOF[n].ravel()
        yy = np.tile(y, 5)
        g = pd.DataFrame({"p": p, "y": yy, "d": pd.qcut(p, 10, labels=False, duplicates="drop")}).groupby("d")
        tabla = g.agg(pred_media=("p", "mean"), real=("y", "mean"), n=("y", "size"))
        a.plot([0, 0.6], [0, 0.6], "--", c="gray"); a.plot(tabla.pred_media, tabla.real, "o-")
        a.set_title(f"{n}"); a.set_xlabel("riesgo predicho (media del decil)"); a.set_ylabel("deserción real")
        lg = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(p / (1 - p)).reshape(-1, 1), yy)
        print(f"\n{n}: pendiente de calibración {lg.coef_[0][0]:.3f} (ideal 1), intercepto {lg.intercept_[0]:+.3f} (ideal 0)")
        print(tabla.round(3).T.to_string())
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "10_calibracion.png", dpi=110); plt.close()

    print("\n--- ¿Ayuda un calibrador? Sin calibrar vs Platt (sigmoid) vs isotónica, DENTRO de cada fold (25 folds) ---")
    res2 = Parallel(n_jobs=8)(delayed(un_fold)(n, MODELOS[n], m, i, tr, te, X, y)
                              for n in ["M1 (6 vars, con gpa)", "M2 (5 vars, sin gpa)"] for m in (None, "sigmoid", "isotonic")
                              for i, tr, te in folds)
    R = pd.DataFrame([{"modelo": r[0], "método": r[1] or "sin calibrar", "fold": r[2], "Brier": r[5], "ECE": r[6], "PR_AUC": r[7]} for r in res2])
    ag = R.groupby(["modelo", "método"])[["Brier", "ECE", "PR_AUC"]].agg(["mean", "std"])
    print(ag.round(4).to_string())
    ag.to_csv(RAIZ / "reports" / "tablas" / "calibracion_calibradores.csv")
    for n in ["M1 (6 vars, con gpa)", "M2 (5 vars, sin gpa)"]:
        w = R[R.modelo == n].pivot(index="fold", columns="método", values="Brier")
        for m in ("sigmoid", "isotonic"):
            dd = w[m] - w["sin calibrar"]
            print(f"  {n}: Brier {m} − sin calibrar = {dd.mean():+.5f} ± {dd.std():.5f} (mejora en {100 * (dd < 0).mean():.0f} % de los folds)")

    # ---------------------------------------------------- 3. cortes top-k
    print("\n=== 3. Cortes top-k (puntaje = promedio de las 5 predicciones fuera de fold; por 1.000 alumnos) ===")
    prom = {n: OOF[n].mean(axis=0) for n in MODELOS}
    b2 = -X["gpa"].fillna(X["gpa"].median()).to_numpy()  # regla ingenua (benchmark): gpa más bajo
    for n in ["M1 (6 vars, con gpa)", "M2 (5 vars, sin gpa)"]:
        t = topk_tabla(y, prom[n])
        t.to_csv(RAIZ / "reports" / "tablas" / f"umbrales_{n[:2]}.csv")
        print(f"\n{n}:"); print(t.round(3).to_string())
    tb = topk_tabla(y, b2)
    print("\nBenchmark B2 (regla: gpa más bajo), mismos cortes:")
    print(tb[["marcados_x1000", "precisión", "recall", "lift"]].round(3).to_string())

    # ---------------------------------------------------- 4. confusión y curvas
    print("\n=== 4. Matriz de confusión (por 1.000 alumnos; modelo M1) ===")
    t = topk_tabla(y, prom["M1 (6 vars, con gpa)"])
    for c in ("10 %", "20 %", "30 %"):
        r = t.loc[c]
        print(f"  Corte top {c} (umbral p ≥ {r.umbral_prob:.3f}): "
              f"VP={r.VP_x1000:.0f}  FP={r.FP_x1000:.0f}  FN={r.FN_x1000:.0f}  VN={r.VN_x1000:.0f}  "
              f"-> de {r.marcados_x1000:.0f} marcados, {r.VP_x1000:.0f} desertan (precisión {r['precisión']:.2f}); "
              f"se detecta el {100 * r.recall:.0f} % de los que desertan")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n in ["M1 (6 vars, con gpa)", "M2 (5 vars, sin gpa)"]:
        f, tp, _ = roc_curve(y, prom[n]); ax[0].plot(f, tp, label=f"{n[:2]} AUC {roc_auc_score(y, prom[n]):.3f}")
        pr, rc, _ = precision_recall_curve(y, prom[n]); ax[1].plot(rc, pr, label=f"{n[:2]} PR-AUC {average_precision_score(y, prom[n]):.3f}")
    ax[0].plot([0, 1], [0, 1], "--", c="gray"); ax[0].set_xlabel("falsos positivos (tasa)"); ax[0].set_ylabel("recall"); ax[0].set_title("ROC"); ax[0].legend()
    ax[1].axhline(prev, ls="--", c="gray"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precisión"); ax[1].set_title("Precisión–Recall"); ax[1].legend()
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "11_roc_pr.png", dpi=110); plt.close()

    # ---------------------------------------------------- 5. equidad
    print("\n=== 5. Equidad por TRAMOS DE INGRESO (quintiles de dev) y por BECA (corte: top 20 % por modelo) ===")
    q = pd.qcut(X["family_income"], 5, labels=["Q1 (más bajo)", "Q2", "Q3", "Q4", "Q5 (más alto)"])
    lim = X.groupby(q, observed=True)["family_income"].agg(["min", "max"])
    print("Tramos (CLP mensual):"); print(lim.round(0).astype(int).to_string())
    print(f"Correlación (Spearman) de family_income con: " + ", ".join(
        f"{c}={X['family_income'].corr(X[c].astype(float), method='spearman'):+.3f}" for c in ["gpa", "failed_courses", "study_hours", "scholarship", "attendance"]))
    rng = np.random.default_rng(S)
    idx = rng.integers(0, len(d), size=(B, len(d)))

    def metricas_grupo(s, mask_grupo, yy, corte):
        marc = s >= corte
        g = mask_grupo
        pos, neg = (yy == 1) & g, (yy == 0) & g
        return {"n": int(g.sum()), "tasa_real": yy[g].mean(), "riesgo_predicho": s[g].mean(),
                "marcados_%": 100 * marc[g].mean(), "recall": marc[pos].mean() if pos.sum() else np.nan,
                "FPR": marc[neg].mean() if neg.sum() else np.nan, "precisión": yy[g & marc].mean() if (g & marc).sum() else np.nan}

    equid = {}
    for n in MODELOS:
        s = prom[n]
        corte = np.sort(s)[::-1][int(round(0.20 * len(s))) - 1]
        filas = {}
        for nombre_g, serie in [("ingreso", q.astype(str).to_numpy()), ("beca", np.where(X["scholarship"] == 1, "con beca", "sin beca"))]:
            for gname in pd.unique(serie) if nombre_g == "beca" else q.cat.categories:
                filas[(nombre_g, gname)] = metricas_grupo(s, serie == gname, y, corte)
        E = pd.DataFrame(filas).T
        equid[n] = E
        E.to_csv(RAIZ / "reports" / "tablas" / f"equidad_{n[:2]}.csv")
        print(f"\n{n} — corte p ≥ {corte:.3f}:")
        print(E.round(3).to_string())
        # brechas Q1 − Q5 con bootstrap
        q1, q5 = (q == "Q1 (más bajo)").to_numpy(), (q == "Q5 (más alto)").to_numpy()
        brecha = {"recall": [], "FPR": [], "marcados_%": [], "sesgo_calibración": []}
        for b in idx[:500]:  # 500 remuestras para las brechas por grupo
            yb, sb = y[b], s[b]
            m1, m5 = metricas_grupo(sb, q1[b], yb, corte), metricas_grupo(sb, q5[b], yb, corte)
            for k in ("recall", "FPR", "marcados_%"):
                brecha[k].append(m1[k] - m5[k])
            brecha["sesgo_calibración"].append((m1["riesgo_predicho"] - m1["tasa_real"]) - (m5["riesgo_predicho"] - m5["tasa_real"]))
        print("  Brecha Q1 − Q5 (bajo − alto ingreso), IC95 bootstrap (500 remuestras):")
        for k, v in brecha.items():
            v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5])
            est = (equid[n].loc[("ingreso", "Q1 (más bajo)"), k if k != "sesgo_calibración" else "riesgo_predicho"]
                   - equid[n].loc[("ingreso", "Q5 (más alto)"), k if k != "sesgo_calibración" else "riesgo_predicho"]) if k != "sesgo_calibración" else (
                (equid[n].loc[("ingreso", "Q1 (más bajo)"), "riesgo_predicho"] - equid[n].loc[("ingreso", "Q1 (más bajo)"), "tasa_real"])
                - (equid[n].loc[("ingreso", "Q5 (más alto)"), "riesgo_predicho"] - equid[n].loc[("ingreso", "Q5 (más alto)"), "tasa_real"]))
            print(f"    {k:18} {est:+.3f}  IC95 [{lo:+.3f}; {hi:+.3f}] -> {'diferencia demostrable' if lo > 0 or hi < 0 else 'sin diferencia demostrable'}")

    print("\n--- Quitar el ingreso del modelo (M3 vs M1): ¿cuánto aporta y cómo cambia la equidad? ---")
    for n in ("M1 (6 vars, con gpa)", "M3 (5 vars, sin ingreso)"):
        pr = np.mean([average_precision_score(y, OOF[n][r]) for r in range(5)])
        au = np.mean([roc_auc_score(y, OOF[n][r]) for r in range(5)])
        print(f"  {n:28} PR-AUC {pr:.4f}  AUC {au:.4f}")
    e1, e3 = equid["M1 (6 vars, con gpa)"].loc["ingreso"], equid["M3 (5 vars, sin ingreso)"].loc["ingreso"]
    cmp_ = pd.DataFrame({"marcados%_M1": e1["marcados_%"], "marcados%_M3(sin ingreso)": e3["marcados_%"],
                         "recall_M1": e1["recall"], "recall_M3": e3["recall"], "FPR_M1": e1["FPR"], "FPR_M3": e3["FPR"],
                         "tasa_real": e1["tasa_real"]})
    print(cmp_.round(3).to_string())
    print("(Quitar el ingreso no garantiza equidad: otras variables pueden actuar de sustitutas; por eso se vuelve a medir por tramo.)")


if __name__ == "__main__":
    main()
