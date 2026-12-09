"""Fase 4 — Evidencia de fuga con el pipeline real. SOLO desarrollo (data/dev.csv).

1) Ablación individual y por bloque (¿alguna variable concentra la señal?).
2) Etiqueta barajada con el pipeline real (no solo con el auditor).
3) Nulos informativos: dropout según número de nulos.
4) Integridad del holdout: hash de ids, disjunción con dev, y qué scripts leen el CSV original.
Salida: reports/fuga_fase4.txt (vía tee) y reports/tablas/ablacion.csv
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
SEED = 42
T = "dropout"
d = pd.read_csv(RAIZ / "data" / "dev.csv")
y = d[T]
X = d.drop(columns=["id", T])
FEATS = list(X.columns)


def lr():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=2000))


def hgb():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         HistGradientBoostingClassifier(random_state=SEED))


def folds(cols, modelo, scoring="average_precision"):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    return cross_val_score(modelo(), X[cols], y, cv=cv, scoring=scoring, n_jobs=4)


print("=" * 8, "1. Ablación (LR y HGB, CV 5x5 semilla 42; ΔPR-AUC = sin − con, pareado por fold)", "=" * 8)
bloques = {
    "SIN gpa": ["gpa"],
    "SIN attendance": ["attendance"],
    "SIN failed_courses": ["failed_courses"],
    "SIN scholarship": ["scholarship"],
    "SIN family_income": ["family_income"],
    "SIN study_hours": ["study_hours"],
    "SIN bloque académico (gpa+attendance+failed_courses)": ["gpa", "attendance", "failed_courses"],
    "SIN gpa+attendance (medidas posiblemente tardías)": ["gpa", "attendance"],
    "SIN bloque socioeconómico (family_income+scholarship)": ["family_income", "scholarship"],
}
filas = []
base = {n: folds(FEATS, f) for n, f in [("LR", lr), ("HGB", hgb)]}
baseauc = {n: folds(FEATS, f, "roc_auc") for n, f in [("LR", lr), ("HGB", hgb)]}
for n in base:
    print(f"BASE {n}: PR-AUC {base[n].mean():.4f} ± {base[n].std():.3f} | AUC {baseauc[n].mean():.4f}")
for nombre, quitar in bloques.items():
    cols = [c for c in FEATS if c not in quitar]
    for n, f in [("LR", lr), ("HGB", hgb)]:
        s = folds(cols, f)
        dlt = s - base[n]
        filas.append({"escenario": nombre, "modelo": n, "PRAUC": s.mean(), "dPRAUC": dlt.mean(),
                      "sd_dPR": dlt.std(), "AUC": folds(cols, f, "roc_auc").mean(),
                      "folds_que_empeoran_%": 100 * (dlt < 0).mean()})
abl = pd.DataFrame(filas)
pd.options.display.width = 200
print(abl.round(4).to_string(index=False))
(RAIZ / "reports" / "tablas").mkdir(parents=True, exist_ok=True)
abl.to_csv(RAIZ / "reports" / "tablas" / "ablacion.csv", index=False)

print("\n" + "=" * 8, "2. Etiqueta barajada con el pipeline real (AUC, CV 5, 20 permutaciones)", "=" * 8)
rng = np.random.default_rng(SEED)
for n, f in [("LR", lr), ("HGB", hgb)]:
    r = []
    for k in range(20):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        r.append(cross_val_score(f(), X, yp, cv=StratifiedKFold(5, shuffle=True, random_state=k),
                                 scoring="roc_auc", n_jobs=4).mean())
    print(f"{n}: media {np.mean(r):.3f}, mín {np.min(r):.3f}, máx {np.max(r):.3f}  (esperado ≈ 0,50)")

print("\n" + "=" * 8, "3. Nulos informativos: dropout según cantidad de nulos por fila", "=" * 8)
nn = X[["gpa", "attendance", "study_hours"]].isna().sum(axis=1)
print(d.groupby(nn)[T].agg(n="size", tasa_dropout="mean").round(3).to_string())

print("\n" + "=" * 8, "4. Integridad del holdout", "=" * 8)
meta = json.loads((RAIZ / "reports" / "paso00.json").read_text())
h = RAIZ / "reports" / "holdout_ids.csv"
ids_h = set(pd.read_csv(h)["id"])
print("sha256 holdout_ids coincide con paso00.json:", hashlib.sha256(h.read_bytes()).hexdigest() == meta["sha256_holdout_ids"])
print("sha256 dev.csv coincide con paso00.json:", hashlib.sha256((RAIZ / "data" / "dev.csv").read_bytes()).hexdigest() == meta["sha256_dev"])
print(f"ids dev ∩ ids holdout = {len(set(d['id']) & ids_h)} (debe ser 0); n_holdout = {len(ids_h)}")
leen = []
for p in sorted((RAIZ / "src").glob("*.py")):
    if re.search(r"ANEXO_N1_dataset|holdout_ids", p.read_text()):
        leen.append(p.name)
print("Scripts de src/ que mencionan el CSV original o los ids del holdout:", leen)
