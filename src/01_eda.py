"""Fase 3 / 3b — EDA enfocada en decisiones. SOLO desarrollo (data/dev.csv).

Salidas: reports/figuras/*.png, reports/tablas/*.csv, reports/eda_resumen.txt
Semilla fija 42. No modifica datos.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
DEV = RAIZ / "data" / "dev.csv"
FIG = RAIZ / "reports" / "figuras"
TAB = RAIZ / "reports" / "tablas"
SEED = 42
CONT = ["gpa", "attendance", "study_hours", "family_income", "library_use"]
DISC = ["failed_courses", "activities"]
BIN = ["scholarship"]
FEATS = CONT + DISC + BIN
T = "dropout"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
pd.options.display.width = 200
pd.options.display.float_format = "{:,.3f}".format


def titulo(t: str) -> None:
    print(f"\n{'=' * 8} {t} {'=' * 8}")


def guardar(nombre: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / nombre, dpi=110)
    plt.close()


d = pd.read_csv(DEV)
assert "dropout" in d and len(d) == 3200, "se esperaba data/dev.csv (3.200 filas)"
y = d[T]

# ---------------------------------------------------------------- 1. Resumen
titulo("1. Resumen: tipos y estadísticos (dev)")
print(d.dtypes.to_string())
desc = d[FEATS].describe(percentiles=[.01, .05, .5, .95, .99]).T
print(desc.to_string())
desc.to_csv(TAB / "describe.csv")

titulo("1b. Asimetría, curtosis y normalidad (Shapiro sobre 1.000 al azar; solo orientativo)")
filas = []
for c in CONT + DISC:
    x = d[c].dropna()
    m = x.sample(min(1000, len(x)), random_state=SEED)
    filas.append({"var": c, "skew": stats.skew(x), "curtosis_exc": stats.kurtosis(x),
                  "shapiro_p": stats.shapiro(m).pvalue, "ceros": int((x == 0).sum()),
                  "en_tope_max": int((x == x.max()).sum())})
asim = pd.DataFrame(filas).set_index("var")
print(asim.to_string())
asim.to_csv(TAB / "asimetria.csv")

# histogramas + Q-Q
fig, ax = plt.subplots(2, len(CONT), figsize=(4 * len(CONT), 7))
for i, c in enumerate(CONT):
    x = d[c].dropna()
    sns.histplot(x, bins=40, ax=ax[0, i], color="#4C72B0")
    ax[0, i].set_title(f"{c} (skew {stats.skew(x):.2f})")
    stats.probplot(x, dist="norm", plot=ax[1, i])
    ax[1, i].set_title("Q-Q normal")
guardar("01_hist_qq.png")

# ----------------------------------------------------------- 2. Nulos y clase
titulo("2. Nulos: por columna y por clase (3b Completitud)")
nul = pd.DataFrame({"nulos": d[FEATS].isna().sum(), "pct": 100 * d[FEATS].isna().mean()})
print(nul[nul.nulos > 0].to_string())
print(f"Filas con >=1 nulo: {int(d[FEATS].isna().any(axis=1).sum())} "
      f"({100 * d[FEATS].isna().any(axis=1).mean():.1f} %)")
print(f"Filas con 2 o más nulos: {int((d[FEATS].isna().sum(axis=1) >= 2).sum())}")
filas = []
for c in ["gpa", "attendance", "study_hours"]:
    m = d[c].isna()
    tab = pd.crosstab(m, y)
    chi = stats.chi2_contingency(tab)
    filas.append({"var": c, "n_nulos": int(m.sum()), "dropout_con_nulo": y[m].mean(),
                  "dropout_sin_nulo": y[~m].mean(), "diferencia_pp": 100 * (y[m].mean() - y[~m].mean()),
                  "p_chi2": chi.pvalue})
nc = pd.DataFrame(filas).set_index("var")
print(nc.to_string())
nc.to_csv(TAB / "nulos_por_clase.csv")
anynull = d[["gpa", "attendance", "study_hours"]].isna().any(axis=1)
print(f"Dropout con algún nulo: {y[anynull].mean():.3f} vs sin ningún nulo: {y[~anynull].mean():.3f} "
      f"(p chi2 = {stats.chi2_contingency(pd.crosstab(anynull, y)).pvalue:.3f})")

# ------------------------------------------------------ 3. Señal por variable
titulo("3. Señal por variable: pruebas de hipótesis (numérica vs clase)")
filas = []
for c in FEATS:
    x = d[c]
    ok = x.notna()
    a, b = x[ok & (y == 1)], x[ok & (y == 0)]
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    w = stats.ttest_ind(a, b, equal_var=False)
    auc = roc_auc_score(y[ok], x[ok])
    d_cohen = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    filas.append({"var": c, "media_dropout1": a.mean(), "media_dropout0": b.mean(),
                  "mediana_1": a.median(), "mediana_0": b.median(),
                  "p_MannWhitney": u.pvalue, "p_Welch": w.pvalue,
                  "d_Cohen": d_cohen, "AUC": auc, "delta_Cliff": 2 * auc - 1})
h = pd.DataFrame(filas).set_index("var")
# Holm por comparaciones múltiples (sobre Mann-Whitney)
orden = h["p_MannWhitney"].sort_values().index
m = len(h)
holm, prev = {}, 0.0
for k, v in enumerate(orden):
    prev = max(prev, min(1.0, (m - k) * h.loc[v, "p_MannWhitney"]))
    holm[v] = prev
h["p_Holm"] = pd.Series(holm)
print(h.sort_values("p_MannWhitney").to_string())
h.to_csv(TAB / "pruebas_hipotesis.csv")
chi = stats.chi2_contingency(pd.crosstab(d["scholarship"], y))
print(f"\nChi-cuadrado scholarship vs dropout: chi2={chi.statistic:.2f}, p={chi.pvalue:.4f}")
for c in ["scholarship", "failed_courses", "activities"]:
    t = d.groupby(c)[T].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "tasa_dropout"})
    print(f"\nTasa de dropout por {c}:\n{t.to_string()}")
    t.to_csv(TAB / f"tasa_por_{c}.csv")

# tasa por deciles/bins de las continuas
fig, ax = plt.subplots(1, len(CONT), figsize=(4.2 * len(CONT), 3.8))
for i, c in enumerate(CONT):
    q = pd.qcut(d[c], 8, duplicates="drop")
    g = d.groupby(q, observed=True)[T].mean()
    ax[i].plot(range(len(g)), g.values, marker="o")
    ax[i].axhline(y.mean(), ls="--", c="gray")
    ax[i].set_title(f"Tasa dropout por octil de {c}")
    ax[i].set_xlabel("octil (bajo→alto)")
guardar("02_tasa_por_octil.png")

fig, ax = plt.subplots(1, len(CONT), figsize=(4.2 * len(CONT), 4))
for i, c in enumerate(CONT):
    sns.boxplot(data=d, x=T, y=c, ax=ax[i], hue=T, legend=False, palette="Set2")
    ax[i].set_title(f"{c} por dropout")
guardar("03_boxplots_por_clase.png")

# ------------------------------------------------------------- 4. Redundancia
titulo("4. Redundancia: correlaciones Pearson y Spearman (|r|>0,8 se revisa)")
pe = d[FEATS].corr(method="pearson")
sp = d[FEATS].corr(method="spearman")
mx = max(abs(pe.values[np.triu_indices(len(FEATS), 1)]).max(), abs(sp.values[np.triu_indices(len(FEATS), 1)]).max())
print(f"Máx |r| entre pares de predictores: Pearson {abs(pe.values[np.triu_indices(len(FEATS), 1)]).max():.3f}, "
      f"Spearman {abs(sp.values[np.triu_indices(len(FEATS), 1)]).max():.3f}")
print("Pares con |r|>0,8:", [(a, b) for i, a in enumerate(FEATS) for b in FEATS[i + 1:]
                              if abs(pe.loc[a, b]) > .8 or abs(sp.loc[a, b]) > .8] or "ninguno")
pe.to_csv(TAB / "corr_pearson.csv")
sp.to_csv(TAB / "corr_spearman.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(pe, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[0]); ax[0].set_title("Pearson")
sns.heatmap(sp, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1]); ax[1].set_title("Spearman")
guardar("04_correlaciones.png")

titulo("4b. PCA como diagnóstico (continuas, mediana + estandarizadas, ajustado en dev)")
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[CONT]))
pca = PCA(random_state=SEED).fit(Z)
print("Varianza explicada por componente:", np.round(pca.explained_variance_ratio_, 3).tolist())
print("Acumulada:", np.round(np.cumsum(pca.explained_variance_ratio_), 3).tolist())
print(pd.DataFrame(pca.components_[:3].T, index=CONT, columns=["PC1", "PC2", "PC3"]).to_string())
plt.figure(figsize=(5, 3.5))
plt.bar(range(1, len(CONT) + 1), pca.explained_variance_ratio_)
plt.title("PCA: varianza explicada"); plt.xlabel("componente")
guardar("05_pca.png")

# --------------------------------------------------------- 5. Calidad (3b)
titulo("5. Reglas de calidad / coherencia → filas afectadas")
reglas = {
    "gpa fuera de [1,7]": ((d.gpa < 1) | (d.gpa > 7)).sum(),
    "gpa == 7,0 (tope)": (d.gpa == 7).sum(),
    "attendance fuera de [0,1]": ((d.attendance < 0) | (d.attendance > 1)).sum(),
    "attendance == 1,0 (tope)": (d.attendance == 1).sum(),
    "failed_courses fuera de [0,10] o no entero": ((d.failed_courses < 0) | (d.failed_courses > 10) | (d.failed_courses % 1 != 0)).sum(),
    "study_hours < 0": (d.study_hours < 0).sum(),
    "study_hours > 40": (d.study_hours > 40).sum(),
    "study_hours > 60": (d.study_hours > 60).sum(),
    "study_hours > 168 (imposible por semana)": (d.study_hours > 168).sum(),
    "study_hours == 0": (d.study_hours == 0).sum(),
    "family_income < 100.000": (d.family_income < 100000).sum(),
    "family_income == 100.000 (piso)": (d.family_income == 100000).sum(),
    "library_use < 0": (d.library_use < 0).sum(),
    "library_use == 0": (d.library_use == 0).sum(),
    "activities < 0": (d.activities < 0).sum(),
    "scholarship no binaria": (~d.scholarship.isin([0, 1])).sum(),
    "dropout no binaria": (~d.dropout.isin([0, 1])).sum(),
}
rq = pd.Series(reglas, name="filas")
print(rq.astype(int).to_string())
rq.to_csv(TAB / "reglas_calidad.csv")

titulo("5b. study_hours == 0 y study_hours > 40: ¿qué son?")
z = d.study_hours == 0
print(f"study_hours == 0: n={int(z.sum())}, dropout={y[z].mean():.3f} (resto {y[~z & d.study_hours.notna()].mean():.3f}); "
      f"p chi2={stats.chi2_contingency(pd.crosstab(z[d.study_hours.notna()], y[d.study_hours.notna()])).pvalue:.4f}")
print("Mediana de gpa / attendance / failed_courses en el grupo ==0 vs el resto:")
print(pd.DataFrame({"==0": d.loc[z, ["gpa", "attendance", "failed_courses", "family_income"]].median(),
                    "resto": d.loc[~z, ["gpa", "attendance", "failed_courses", "family_income"]].median()}).to_string())
print("Distribución de los valores positivos más bajos de study_hours:", np.round(d.study_hours[d.study_hours > 0].nsmallest(8).values, 3).tolist())
hi = d.study_hours > 40
print(f"study_hours > 40: n={int(hi.sum())}, dropout={y[hi].mean():.3f}")
print(d.loc[d.study_hours > 60, ["id", "gpa", "attendance", "failed_courses", "study_hours", "dropout"]].to_string(index=False))

# ----------------------------------------------- 6. Anomalías multivariadas
titulo("6. Anomalías multivariadas (Isolation Forest, continuas imputadas+estandarizadas)")
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED).fit(Z)
flag = iso.predict(Z) == -1
sc = -iso.score_samples(Z)
print(f"Marcadas: {int(flag.sum())} de {len(d)} (1 %). Dropout entre marcadas: {y[flag].mean():.3f} (general {y.mean():.3f})")
top = d.assign(score=sc).loc[flag].sort_values("score", ascending=False).head(10)
print(top[["id", "gpa", "attendance", "study_hours", "family_income", "library_use", "failed_courses", "dropout", "score"]].to_string(index=False))
top.to_csv(TAB / "anomalias_top10.csv", index=False)

# ------------------------------------------------------ 7. Representatividad
titulo("7. Representatividad / sesgos (subgrupos de dev)")
print("Sin columna de colegio, género ni periodo: representatividad por grupo NO VERIFICABLE.")
print(f"Alumnos con beca: {int(d.scholarship.sum())} ({100 * d.scholarship.mean():.1f} %); sin beca: {int((1 - d.scholarship).sum())}")
print("Subgrupos pequeños: failed_courses==6 ->", int((d.failed_courses == 6).sum()),
      "filas; activities>=9 ->", int((d.activities >= 9).sum()), "filas.")
print("\nEDA terminado. Figuras en reports/figuras/, tablas en reports/tablas/.")
