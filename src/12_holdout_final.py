"""Fase 12 — HOLDOUT FINAL. SE EJECUTA UNA SOLA VEZ.

Evalúa los artefactos EXACTOS de models/ con el umbral fijado en desarrollo (docs/eleccion_modelo.md).
No reajusta nada. Si el resultado es peor, no se cambia el modelo ni el corte: se investiga y se reporta.
Seguro: aborta si ya existe reports/holdout_resultado.json o si algún hash difiere de la ficha.
Salidas: reports/holdout_resultado.json (solo lectura) y la salida impresa (reports/holdout_fase12.txt vía tee).
"""
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

RES = RAIZ / "reports" / "holdout_resultado.json"
B = 2000
S = V.SEMILLA
pd.options.display.width = 220
pd.options.display.float_format = "{:,.4f}".format
warnings.simplefilter("ignore")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    return float((g.size() / len(y) * (g["p"].mean() - g["y"].mean()).abs()).sum())


def evaluar(y, p, umbral, gpa=None, b4=None):
    marc = p >= umbral
    k = int(marc.sum())
    tp = int(y[marc].sum())
    out = {"n": len(y), "prevalencia": float(y.mean()), "PR_AUC": average_precision_score(y, p), "AUC": roc_auc_score(y, p),
           "Brier": brier_score_loss(y, p), "ECE": ece(y, p), "marcados": k, "marcados_pct": 100 * k / len(y),
           "VP": tp, "FP": k - tp, "FN": int(y.sum()) - tp, "VN": int(len(y) - k - (y.sum() - tp)),
           "precisión": tp / k if k else np.nan, "recall": tp / y.sum(), "lift": (tp / k) / y.mean() if k else np.nan}
    return out


def topk_por(y, score, k):
    sel = np.argsort(-score, kind="stable")[:k]
    tp = int(y[sel].sum())
    return {"precisión": tp / k if k else np.nan, "recall": tp / y.sum()}


def una_particion(tr, te, d, cols, umbral):
    warnings.simplefilter("ignore")
    X = d.drop(columns=["id", V.TARGET])
    y = d[V.TARGET].to_numpy()
    m = preproc.construir_final(cols).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    e = evaluar(y[te], p, umbral)
    return {k: e[k] for k in ("PR_AUC", "AUC", "precisión", "recall", "marcados_pct", "Brier")}


def main():
    if RES.exists():
        sys.exit(f"ABORTADO: {RES.name} ya existe. El holdout se evalúa UNA sola vez.")
    # ---- 0. integridad: nada cambió desde la declaración
    fichas = {v: json.loads((RAIZ / "models" / f"modelo_desercion_{v}.json").read_text()) for v in ("con_gpa", "sin_gpa")}
    for v, f in fichas.items():
        assert sha(RAIZ / "models" / f["artefacto"]) == f["hashes_sha256"]["modelo.joblib"], f"{v}: el artefacto cambió"
        assert sha(RAIZ / "src" / "preproc.py") == f["hashes_sha256"]["preproc.py"], "preproc.py cambió desde la declaración"
        assert sha(RAIZ / "reports" / "holdout_ids.csv") == f["hashes_sha256"]["holdout_ids.csv"], "ids del holdout cambiaron"
        assert sha(RAIZ / "data" / "dev.csv") == f["hashes_sha256"]["dev.csv"], "dev.csv cambió"
    print("Integridad OK: artefactos, preproc.py, dev.csv e ids del holdout coinciden con la ficha y la declaración.")

    # ---- 1. cargar holdout (PRIMERA lectura de sus filas)
    raw = pd.read_csv(RAIZ / "data" / "ANEXO_N1_dataset.csv").drop_duplicates(keep="first").reset_index(drop=True)
    ids_h = set(pd.read_csv(RAIZ / "reports" / "holdout_ids.csv")["id"])
    dev = pd.read_csv(RAIZ / "data" / "dev.csv")
    hold = raw[raw["id"].isin(ids_h)].reset_index(drop=True)
    assert len(hold) == 800 and hold["id"].is_unique and ids_h.isdisjoint(dev["id"])
    assert len(raw) == 4000
    y = hold[V.TARGET].to_numpy()
    Xh = hold.drop(columns=["id", V.TARGET])
    print(f"Holdout: {len(hold)} alumnos únicos, prevalencia {y.mean():.3f} (dev {dev[V.TARGET].mean():.3f})\n")

    # benchmarks entrenados SOLO con dev
    spec = importlib.util.spec_from_file_location("bm", RAIZ / "src" / "04_benchmarks.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    Xd, yd = dev.drop(columns=["id", V.TARGET]), dev[V.TARGET].to_numpy()
    b4 = bm.regresion(["gpa", "failed_courses", "family_income"]).fit(Xd, yd).predict_proba(Xh)[:, 1]
    b5 = bm.regresion(["failed_courses", "family_income"]).fit(Xd, yd).predict_proba(Xh)[:, 1]
    gpa_med = Xd["gpa"].median()
    b2 = -Xh["gpa"].fillna(gpa_med).to_numpy()

    q_cortes = pd.qcut(Xd["family_income"], 5, retbins=True)[1]
    q_cortes[0], q_cortes[-1] = -np.inf, np.inf
    quintil = pd.cut(Xh["family_income"], q_cortes, labels=["Q1 (más bajo)", "Q2", "Q3", "Q4", "Q5 (más alto)"]).astype(str).to_numpy()

    resultado = {}
    rng = np.random.default_rng(S)
    idx = rng.integers(0, len(hold), size=(B, len(hold)))
    todo = pd.concat([raw]).reset_index(drop=True)  # 4000 únicos (estabilidad)
    for v, f in fichas.items():
        m = joblib.load(RAIZ / "models" / f["artefacto"])
        cols = f["columnas_crudas_requeridas"]
        umbral = f["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"]["umbral_probabilidad"]
        p = m.predict_proba(Xh)[:, 1]
        e = evaluar(y, p, umbral)
        ref_dev = f["metricas_calculadas_por_el_pipeline"]
        print("=" * 10, f"{v.upper()} (umbral dev p ≥ {umbral})", "=" * 10)
        print(f"PR-AUC {e['PR_AUC']:.4f} (dev CV {ref_dev['PR_AUC_cv_fuera_de_fold']:.4f}; tasa base {y.mean():.3f}) | "
              f"AUC {e['AUC']:.4f} (dev {ref_dev['AUC_cv_fuera_de_fold']:.4f}) | Brier {e['Brier']:.4f} (dev {ref_dev['Brier_cv_fuera_de_fold']:.4f}) | ECE {e['ECE']:.4f}")
        print(f"Con el corte de dev: marca {e['marcados']} de {e['n']} ({e['marcados_pct']:.1f} %; esperado ≈ 20 %) | "
              f"precisión {e['precisión']:.3f} (dev {ref_dev['corte_top_20pct']['precision_dev']:.3f}) | recall {e['recall']:.3f} "
              f"(dev {ref_dev['corte_top_20pct']['recall_dev']:.3f}) | lift {e['lift']:.2f}")
        print(f"Matriz de confusión: VP={e['VP']} FP={e['FP']} FN={e['FN']} VN={e['VN']}")

        k = e["marcados"]
        bench = {"regla gpa más bajo (B2)": b2, "regresión 3 vars (B4)": b4 if v == "con_gpa" else b5,
                 "tasa base (azar)": None}
        print(f"\nBenchmarks marcando el MISMO número de alumnos (k={k}):")
        fila = {}
        for nombre, sc in bench.items():
            if sc is None:
                fila[nombre] = {"precisión": float(y.mean()), "recall": k / len(y)}
            else:
                fila[nombre] = topk_por(y, sc, k)
        fila[f"MODELO {v}"] = {"precisión": e["precisión"], "recall": e["recall"]}
        print(pd.DataFrame(fila).T.to_string())

        # bootstrap IC95 de las métricas y de las diferencias vs benchmarks (mismo k por remuestra)
        ref_sc = bench["regla gpa más bajo (B2)"]
        ref2 = bench["regresión 3 vars (B4)"]
        bs = {"PR_AUC": [], "AUC": [], "precisión": [], "recall": [], "dPrec_vs_B2": [], "dRec_vs_B2": [], "dPrec_vs_Bexig": [], "dRec_vs_Bexig": []}
        for ib in idx:
            yb, pb = y[ib], p[ib]
            mm = pb >= umbral
            kb = int(mm.sum())
            if kb == 0:
                continue
            tpb = yb[mm].sum()
            bs["PR_AUC"].append(average_precision_score(yb, pb)); bs["AUC"].append(roc_auc_score(yb, pb))
            bs["precisión"].append(tpb / kb); bs["recall"].append(tpb / yb.sum())
            for nom, sc in (("B2", ref_sc[ib]), ("Bexig", ref2[ib])):
                t = topk_por(yb, sc, kb)
                bs[f"dPrec_vs_{nom}"].append(tpb / kb - t["precisión"]); bs[f"dRec_vs_{nom}"].append(tpb / yb.sum() - t["recall"])
        print("\nIC95 bootstrap (2.000 remuestras de los 800 alumnos del holdout):")
        ics = {}
        for kx, vx in bs.items():
            lo, hi = np.percentile(vx, [2.5, 97.5])
            ics[kx] = (float(np.mean(vx)), float(lo), float(hi))
            nota = ""
            if kx.startswith("d"):
                nota = "  -> " + ("MEJOR" if lo > 0 else "PEOR" if hi < 0 else "sin diferencia demostrable")
            print(f"  {kx:16} {np.mean(vx):+.3f}  [{lo:+.3f}; {hi:+.3f}]{nota}" if kx.startswith("d") else
                  f"  {kx:16} {np.mean(vx):.3f}  [{lo:.3f}; {hi:.3f}]")

        # equidad por tramo de ingreso y beca
        print("\nEquidad en el holdout (corte de dev):")
        marc = p >= umbral
        filas = {}
        grupos = [("ingreso", g, quintil == g) for g in ["Q1 (más bajo)", "Q2", "Q3", "Q4", "Q5 (más alto)"]]
        grupos += [("beca", "con beca", Xh["scholarship"].to_numpy() == 1), ("beca", "sin beca", Xh["scholarship"].to_numpy() == 0)]
        for tipo, g, mk in grupos:
            pos, neg = (y == 1) & mk, (y == 0) & mk
            filas[(tipo, g)] = {"n": int(mk.sum()), "tasa_real": y[mk].mean(), "riesgo_predicho": p[mk].mean(),
                                "marcados_%": 100 * marc[mk].mean(), "recall": marc[pos].mean() if pos.sum() else np.nan,
                                "FPR": marc[neg].mean() if neg.sum() else np.nan}
        print(pd.DataFrame(filas).T.to_string())

        # estabilidad: 50 particiones 80/20 sobre los 4.000 únicos (USA TODOS LOS DATOS)
        sss = StratifiedShuffleSplit(n_splits=50, test_size=0.20, random_state=S)
        part = Parallel(n_jobs=8)(delayed(una_particion)(tr, te, todo, cols, umbral) for tr, te in sss.split(todo, todo[V.TARGET]))
        P = pd.DataFrame(part)
        print("\nESTABILIDAD (50 particiones 80/20 de los 4.000 únicos; usa TODOS los datos; reentrena con la misma receta):")
        print(P.describe(percentiles=[.05, .5, .95]).loc[["mean", "std", "min", "5%", "50%", "95%", "max"]].round(4).to_string())
        pos_h = {k_: float((P[k_] <= e[k_ if k_ != "marcados_pct" else "marcados_pct"]).mean() * 100)
                 for k_ in ("PR_AUC", "AUC", "precisión", "recall")}
        print("Percentil del holdout dentro de esa distribución:", {k_: f"{v_:.0f}" for k_, v_ in pos_h.items()})
        fuera = [k_ for k_ in ("PR_AUC", "AUC", "precisión", "recall") if e[k_] < P[k_].min() or e[k_] > P[k_].max()]
        print("Fuera del rango de los 50 holdouts:", fuera or "ninguna métrica")
        resultado[v] = {"umbral": umbral, "holdout": {k_: (float(v_) if not isinstance(v_, (int, str)) else v_) for k_, v_ in e.items()},
                        "benchmarks_mismo_k": fila, "bootstrap_ic95": ics, "estabilidad_50": P.describe().round(5).to_dict(),
                        "percentil_holdout": pos_h, "fuera_de_rango": fuera}
        print()
    RES.write_text(json.dumps(resultado, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    RES.chmod(0o444)
    print(f"Resultado guardado (solo lectura): {RES.name}")


if __name__ == "__main__":
    main()
