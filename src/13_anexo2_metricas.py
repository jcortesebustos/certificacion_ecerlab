"""Métricas para el Anexo 2 (solo desarrollo; el holdout NO se toca).
 A) Dataset inicial vs trabajado (limpieza + imputación + estandarización de la receta final).
 B) Ajuste de parámetros de uso: umbral por defecto 0,5 vs corte top 20 % (predicciones fuera de fold de dev).
Salidas: reports/tablas/anexo2_dataset_antes_despues.csv, anexo2_ajuste_umbral.csv (+ salida impresa).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

warnings.simplefilter("ignore")
pd.options.display.width = 230
pd.options.display.float_format = "{:,.3f}".format
COLS = ["gpa", "family_income", "failed_courses", "study_hours", "scholarship", "attendance"]


def iqr_out(x):
    x = x.dropna()
    q1, q3 = x.quantile([.25, .75])
    return int(((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum())


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    m = preproc.construir_final(COLS).fit(X, y)
    limpio = m.named_steps["limpieza"].transform(X)  # fuera de rango -> NaN
    med = limpio.median()
    imputado = limpio.fillna(med)  # unidades originales, sin nulos
    esc = m[:-1].transform(X)  # estandarizado (+ indicadores)

    print("=== A) Dataset inicial (dev, tal cual) vs trabajado ===")
    print(f"Filas: {len(X)} | filas con >=1 nulo: antes {int(X[COLS].isna().any(axis=1).sum())} -> después {int(imputado.isna().any(axis=1).sum())}")
    filas = []
    for c in COLS:
        a, b = X[c], imputado[c]
        filas.append({"variable": c, "nulos_antes": int(a.isna().sum()), "nulos_después": int(b.isna().sum()),
                      "media_antes": a.mean(), "media_después": b.mean(), "sd_antes": a.std(), "sd_después": b.std(),
                      "asimetría_antes": stats.skew(a.dropna()), "asimetría_después": stats.skew(b),
                      "mín_antes": a.min(), "máx_antes": a.max(), "mín_después": b.min(), "máx_después": b.max(),
                      "outliers_IQR_antes": iqr_out(a), "outliers_IQR_después": iqr_out(b),
                      "anuladas_por_regla": int(limpio[c].isna().sum() - a.isna().sum())})
    T = pd.DataFrame(filas).set_index("variable")
    T.to_csv(RAIZ / "reports" / "tablas" / "anexo2_dataset_antes_despues.csv")
    print(T.T.to_string())
    cont = [c for c in esc.columns if not c.startswith("missingindicator") and c != "scholarship"]
    print("\nTras estandarizar (receta final ajustada con todo dev): media / desviación por variable:")
    print(pd.DataFrame({"media": esc[cont].mean(), "sd": esc[cont].std(ddof=0)}).round(4).T.to_string())
    print("Columnas del modelo:", list(esc.columns))

    print("\n=== B) Ajuste de parámetros de uso: umbral por defecto 0,5 vs corte elegido (M1, dev fuera de fold) ===")
    oof = np.load(RAIZ / "reports" / "oof" / "fase11_modelos_oof.npz")
    p = oof["M1"].mean(axis=0)
    filas = []
    for nombre, u in [("ANTES: umbral por defecto 0,50", 0.50), ("DESPUÉS: corte top 20 % (p ≥ 0,3718)", 0.3718),
                      ("(ref.) top 10 % (p ≥ 0,463)", 0.463), ("(ref.) top 30 % (p ≥ 0,310)", 0.310)]:
        marc = p >= u
        tp = int(y[marc].sum())
        prec, rec = (tp / marc.sum() if marc.sum() else np.nan), tp / y.sum()
        filas.append({"configuración": nombre, "marcados_%": 100 * marc.mean(), "marcados_x1000": 1000 * marc.mean(),
                      "desertores_detectados_x1000": 1000 * tp / len(y), "falsas_alarmas_x1000": 1000 * (marc.sum() - tp) / len(y),
                      "precisión": prec, "recall": rec, "F1": 2 * prec * rec / (prec + rec) if marc.sum() else np.nan,
                      "lift": prec / y.mean() if marc.sum() else np.nan})
    B = pd.DataFrame(filas).set_index("configuración")
    B.to_csv(RAIZ / "reports" / "tablas" / "anexo2_ajuste_umbral.csv")
    print(B.to_string())
    print(f"\nPrevalencia dev {y.mean():.3f}: en cada 1.000 alumnos desertan {1000 * y.mean():.0f}.")


if __name__ == "__main__":
    main()
