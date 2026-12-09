"""Fase 8 (no supervisado) — K-Means SIN la etiqueta sobre las variables continuas. Solo dev.

Variables: gpa, attendance, study_hours, family_income, library_use (limpieza -> mediana -> estandarizar).
k=2..8: codo (inercia), silhouette y ESTABILIDAD (ARI medio entre 10 semillas). Perfil de segmentos
en unidades originales y tasa de dropout. AUC del segmento como predictor (en CV, dentro de cada fold).
Nota: el ajuste exploratorio de k usa todo dev SIN etiqueta; la evaluación predictiva ajusta todo en train.
Salidas: reports/tablas/kmeans_*.csv, reports/figuras/08_kmeans_k.png, 09_pca_segmentos.png
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

S = V.SEMILLA
CONT = ["gpa", "attendance", "study_hours", "family_income", "library_use"]
pd.options.display.width = 220
pd.options.display.float_format = "{:,.3f}".format
warnings.simplefilter("ignore")


def transformador():
    return Pipeline([("limpieza", preproc._paso_limpieza(False)),
                     ("sel", ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")),
                                                                ("e", StandardScaler())]), CONT)],
                                               verbose_feature_names_out=False))])


def main():
    d = V.cargar_dev()
    y = d[V.TARGET].to_numpy()
    X = d.drop(columns=["id", V.TARGET])
    Z = transformador().fit_transform(X)  # exploratorio, sin etiqueta

    print("=== Elección de k (variables continuas estandarizadas, SIN etiqueta) ===")
    filas = []
    for k in range(2, 9):
        modelos = [KMeans(n_clusters=k, n_init=1, random_state=s).fit(Z) for s in range(10)]
        etiquetas = [m.labels_ for m in modelos]
        ari = np.mean([adjusted_rand_score(a, b) for a, b in combinations(etiquetas, 2)])
        mejor = min(modelos, key=lambda m: m.inertia_)
        sil = silhouette_score(Z, mejor.labels_)
        filas.append({"k": k, "inercia": mejor.inertia_, "silhouette": sil, "ARI_entre_semillas": ari})
    K = pd.DataFrame(filas).set_index("k")
    print(K.to_string())
    K.to_csv(RAIZ / "reports" / "tablas" / "kmeans_eleccion_k.csv")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, c in zip(ax, K.columns):
        a.plot(K.index, K[c], "o-"); a.set_title(c); a.set_xlabel("k")
    ax[1].axhline(0.25, ls="--", c="gray")
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "08_kmeans_k.png", dpi=110); plt.close()

    k = int(K["silhouette"].idxmax())
    print(f"\nk elegido = {k} (máximo silhouette = {K.loc[k, 'silhouette']:.3f}; "
          f"ARI entre semillas = {K.loc[k, 'ARI_entre_semillas']:.3f})")
    if K["silhouette"].max() < 0.25:
        print("-> Silhouette < 0,25 en TODOS los k: NO hay grupos naturales. Los segmentos son una partición "
              "arbitraria del espacio, no estructura real.")
    km = KMeans(n_clusters=k, n_init=20, random_state=S).fit(Z)
    seg = km.labels_

    print("\n=== Perfil de segmentos (unidades originales; medias) ===")
    Lo = preproc._limpieza(X)[CONT]
    perfil = Lo.groupby(seg).mean()
    perfil.insert(0, "n", pd.Series(seg).value_counts().sort_index())
    perfil["tasa_dropout"] = pd.Series(y).groupby(seg).mean()
    print(perfil.to_string())
    perfil.to_csv(RAIZ / "reports" / "tablas" / "kmeans_perfil.csv")
    print(f"Rango de tasa de dropout entre segmentos: {perfil.tasa_dropout.min():.3f} – {perfil.tasa_dropout.max():.3f} "
          f"(general {y.mean():.3f})")

    print("\n=== ¿Los segmentos coinciden con el riesgo? AUC del segmento como predictor (CV 5x5, todo ajustado en train) ===")
    aucs = []
    for i, tr, te in V.folds(d):
        t = transformador().fit(X.iloc[tr])
        m = KMeans(n_clusters=k, n_init=10, random_state=S).fit(t.transform(X.iloc[tr]))
        riesgo = pd.Series(y[tr]).groupby(m.labels_).mean()
        s = riesgo.reindex(m.predict(t.transform(X.iloc[te]))).to_numpy()
        aucs.append(roc_auc_score(y[te], s))
    aucs = np.array(aucs)
    print(f"AUC = {aucs.mean():.3f} ± {aucs.std():.3f}  (regresión logística: 0,721; azar: 0,500)")

    print("\n=== PCA 2D para visualizar ===")
    P = PCA(n_components=2, random_state=S).fit(Z)
    Q = P.transform(Z)
    print("Varianza explicada PC1+PC2:", np.round(P.explained_variance_ratio_, 3).tolist(),
          "= ", round(P.explained_variance_ratio_.sum(), 3))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(Q[:, 0], Q[:, 1], c=seg, s=6, cmap="tab10"); ax[0].set_title(f"K-Means k={k}")
    ax[1].scatter(Q[:, 0], Q[:, 1], c=y, s=6, cmap="coolwarm", alpha=0.6); ax[1].set_title("dropout (rojo = 1)")
    for a in ax:
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    plt.tight_layout(); plt.savefig(RAIZ / "reports" / "figuras" / "09_pca_segmentos.png", dpi=110); plt.close()


if __name__ == "__main__":
    main()
