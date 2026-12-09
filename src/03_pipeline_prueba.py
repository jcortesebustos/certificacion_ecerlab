"""Fase 6 — Pruebas obligatorias del pipeline (solo dev). Datos CHILENOS (notas 1–7, CLP).
 A) estadísticos ajustados solo con train (el scaler coincide con la media de train, no de todo dev),
 B) coeficientes con signo coherente (el AUC no prueba que el preprocesamiento esté bien),
 C) joblib + PROCESO NUEVO + filas crudas absurdas en TODAS las columnas (absurdo == NaN),
    formato numérico chileno, reglas congeladas dentro del artefacto, sha256 del código,
 D) etiqueta barajada con el pipeline real,
 E) contexto del AUC del split interno (distribución en 100 particiones 80/20).
Los artefactos de prueba van a models/prueba_fase6_*.joblib (no son el modelo entregado).
"""
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402

MODELOS = RAIZ / "models"
MODELOS.mkdir(exist_ok=True)
d = pd.read_csv(RAIZ / "data" / "dev.csv")
y = d["dropout"]
Xtr, Xte, ytr, yte = train_test_split(d, y, test_size=0.2, stratify=y, random_state=preproc.SEMILLA)
pd.options.display.width = 200
CONT = [c for c in preproc.FEATURES if c != "scholarship"]

print("=" * 8, "A) Estadísticos solo con train (80/20 estratificado dentro de dev)", "=" * 8)
lin = preproc.construir_lineal().fit(Xtr, ytr)
Ztr, Zte = lin[:-1].transform(Xtr), lin[:-1].transform(Xte)
cont = [c for c in Ztr.columns if not c.startswith("missingindicator") and c != "scholarship"]
res = pd.DataFrame({"media_train": Ztr[cont].mean(), "sd_train": Ztr[cont].std(ddof=0),
                    "media_test": Zte[cont].mean(), "sd_test": Zte[cont].std(ddof=0)})
print(res.round(4).to_string())
assert np.allclose(res.media_train, 0, atol=1e-8) and np.allclose(res.sd_train, 1, atol=1e-8)
assert not np.allclose(res.media_test, 0, atol=1e-8), "test exactamente 0: sospecha de fuga"
print("OK: train media 0 / sd 1; test cercano pero NO exacto.")
sc = lin.named_steps["prep"].named_transformers_["num"].named_steps["esc"]
imp = lin.named_steps["prep"].named_transformers_["num"].named_steps["imp"]
Ltr = lin.named_steps["limpieza"].transform(Xtr)[CONT]
Ldev = lin.named_steps["limpieza"].transform(d)[CONT]
print("Prueba decisiva: el scaler/imputador coinciden con TRAIN y difieren de TODO dev:")
for c in preproc.CON_NULOS:
    i = CONT.index(c)
    print(f"  mediana {c:12} pipeline={imp.statistics_[i]:.4f} train={Ltr[c].median():.4f} dev_completo={Ldev[c].median():.4f}")
    assert np.isclose(imp.statistics_[i], Ltr[c].median())
mu_tr = Ltr.fillna(pd.Series(imp.statistics_, index=CONT)).mean()
assert np.allclose(sc.mean_, mu_tr.values), "scaler no coincide con la media de train"
print(f"  media family_income scaler={sc.mean_[CONT.index('family_income')]:.1f} train_imputado={mu_tr['family_income']:.1f} "
      f"dev_completo={Ldev['family_income'].mean():.1f}")
print("Nombres de features recuperables:", list(Ztr.columns))
print("sha256 de preproc.py adjunto al pipeline:", lin.sha256_preproc_[:16], "…")

print("\n" + "=" * 8, "B) Coeficientes (variables estandarizadas): ¿signos coherentes?", "=" * 8)
coef = pd.Series(lin.named_steps["modelo"].coef_[0], index=Ztr.columns).sort_values()
esperado = {"gpa": -1, "failed_courses": +1, "family_income": -1, "study_hours": -1, "scholarship": -1}
tabla = pd.DataFrame({"coef": coef})
tabla["signo_esperado"] = pd.Series(esperado).reindex(tabla.index).astype(object).fillna("")
print(tabla.round(4).to_string())
for k, s in esperado.items():
    assert np.sign(coef[k]) == s, f"signo invertido en {k}: revisar preprocesamiento"
print("OK: gpa, failed_courses, family_income, study_hours y scholarship con el signo del EDA.")

print("\n" + "=" * 8, "C) joblib + proceso nuevo + filas crudas absurdas", "=" * 8)
ruta_l, ruta_a = MODELOS / "prueba_fase6_lineal.joblib", MODELOS / "prueba_fase6_arboles.joblib"
arb = preproc.construir_arboles().fit(Xtr, ytr)
joblib.dump(lin, ruta_l)
joblib.dump(arb, ruta_a)
normal = Xte.iloc[[0]].drop(columns=["dropout"])
p_antes = {"lineal": float(lin.predict_proba(normal)[0, 1]), "arboles": float(arb.predict_proba(normal)[0, 1])}

codigo = r'''
import sys, warnings, joblib, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import preproc
rutas = {"lineal": sys.argv[2], "arboles": sys.argv[3]}
base = pd.read_csv(sys.argv[4]).iloc[0].to_dict()
def fila(**c):
    f = dict(base); f.update(c); return pd.DataFrame([f])
ABSURDO = {"gpa": [99, -1, 7.01, "x", np.inf, 1e6],
           "attendance": [5, -0.2, 1.01, "x", np.inf],
           "failed_courses": [11, -1, 2.5e9, "x"] ,
           "study_hours": [40.01, 41, 169, -3, 1e6, "x", np.inf],
           "scholarship": [2, -1, 0.5, "si", True],
           "family_income": [5_000_001, 10_000_001, -1, 1e12, "x", np.inf],
           "activities": [-4, "x", np.inf], "library_use": [5.01, 6, -1, "x", np.inf]}
out = {}
for nombre, ruta in rutas.items():
    m = joblib.load(ruta)
    print(f"--- {nombre}  (sha256 adjunto coincide con el preproc.py actual: {m.sha256_preproc_ == preproc.sha256_preproc()})")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pn = float(m.predict_proba(fila())[0, 1]); out[(nombre, "normal")] = pn
        print(f"  {'fila normal':58} p={pn:.12f}")
        peor = 0.0
        for col, vals in ABSURDO.items():
            ref = float(m.predict_proba(fila(**{col: np.nan}))[0, 1])
            for v in vals:
                p = float(m.predict_proba(fila(**{col: v}))[0, 1])
                assert np.isfinite(p) and 0 <= p <= 1, (col, v, p)
                peor = max(peor, abs(p - ref))
            print(f"  {col:14} {len(vals)} valores absurdos == NaN  (máx |Δ| = {max(abs(float(m.predict_proba(fila(**{col: v}))[0,1]) - ref) for v in vals):.2e})")
        assert peor < 1e-12, f"absurdo != NaN (Δ={peor})"
        # formato chileno: coma decimal y punto de miles
        eq = [("gpa", "5,2", 5.2), ("attendance", "0,85", 0.85), ("study_hours", "12,5", 12.5),
              ("library_use", "1,5", 1.5), ("family_income", "1.042.295", 1042295),
              ("family_income", "$1.042.295", 1042295), ("family_income", "1.042.295,5", 1042295.5),
              ("gpa", " 5,2 ", 5.2)]
        for col, txt, num in eq:
            a = float(m.predict_proba(fila(**{col: txt}))[0, 1]); b = float(m.predict_proba(fila(**{col: num}))[0, 1])
            assert abs(a - b) < 1e-12, (col, txt, a, b)
        print(f"  formato chileno (coma decimal, punto de miles, $): {len(eq)} casos == su valor numérico")
        # sobrantes, orden de columnas y sin id
        f2 = fila(colegio="X", foo=1).drop(columns=["id"]); f2 = f2[sorted(f2.columns)]
        assert abs(float(m.predict_proba(f2)[0, 1]) - pn) < 1e-12
        print("  columnas sobrantes, otro orden y sin id: = fila normal")
        # extremos de ingreso dentro del rango permitido
        for ing in (900, 100000, 2_300_000, 5_000_000, 5_000_001):
            print(f"  family_income={ing:>10,} p={float(m.predict_proba(fila(family_income=ing))[0,1]):.6f}")
        todo = pd.DataFrame([{c: np.nan for c in base}])
        print(f"  {'todo NaN':58} p={float(m.predict_proba(todo)[0,1]):.12f}")
    # entradas inválidas: deben fallar fuerte
    for etiqueta, mal in [("falta gpa", fila().drop(columns=["gpa"])), ("DataFrame vacío", fila().iloc[0:0]),
                          ("columnas duplicadas", pd.concat([fila(), fila()[["gpa"]]], axis=1)),
                          ("no es DataFrame (dict)", {"gpa": 5})]:
        try:
            m.predict_proba(mal); print(f"  {etiqueta}: NO falló (MAL)"); sys.exit(2)
        except Exception as e:
            print(f"  {etiqueta} -> falla explícita: {type(e).__name__}")
    # aviso con recuento al anular
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m.predict_proba(fila(gpa=99, family_income=2e7))
    msgs = [str(x.message) for x in w if "anulados" in str(x.message)]
    print("  aviso al anular:", msgs[0] if msgs else "SIN AVISO (MAL)")
    assert msgs
    # reglas congeladas: editar RANGOS en vivo NO cambia el modelo guardado
    ref = float(m.predict_proba(fila(gpa=6.5))[0, 1])
    preproc.RANGOS["gpa"] = (1.0, 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        despues = float(m.predict_proba(fila(gpa=6.5))[0, 1])
    print(f"  reglas congeladas: p con gpa=6,5 = {ref:.12f} antes y {despues:.12f} tras editar RANGOS en vivo ->",
          "IGUAL" if abs(ref - despues) < 1e-12 else "CAMBIÓ (MAL)")
    assert abs(ref - despues) < 1e-12
    preproc.RANGOS["gpa"] = (1.0, 7.0)
'''
with tempfile.TemporaryDirectory() as tmp:
    ruta_fila = Path(tmp) / "fila_normal.csv"
    normal.to_csv(ruta_fila, index=False)
    sal = subprocess.run([sys.executable, "-I", "-c", codigo, str(RAIZ / "src"), str(ruta_l), str(ruta_a),
                          str(ruta_fila)], capture_output=True, text=True)
print(sal.stdout)
if sal.returncode:
    print("ERROR en proceso nuevo:\n", sal.stderr[-2000:])
    raise SystemExit(1)
print("Predicción fila normal ANTES de guardar:", {k: round(v, 10) for k, v in p_antes.items()})
for i, m in enumerate(["lineal", "arboles"]):
    bloque = sal.stdout.split("--- ")[i + 1]
    despues = float([l for l in bloque.splitlines() if "fila normal" in l][0].split("p=")[1])
    assert abs(despues - p_antes[m]) < 1e-9, f"[{m}] la predicción cambió tras recargar"
print("OK: la predicción de la fila normal no cambia tras guardar y recargar en un proceso nuevo.")

print("\n" + "=" * 8, "D) Etiqueta barajada con el pipeline real (AUC CV 5, 20 permutaciones)", "=" * 8)
rng = np.random.default_rng(preproc.SEMILLA)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for nombre, fab in [("lineal", preproc.construir_lineal), ("arboles", preproc.construir_arboles)]:
        r = []
        for k in range(20):
            yp = pd.Series(rng.permutation(y.values), index=y.index)
            r.append(cross_val_score(fab(), d, yp, cv=StratifiedKFold(5, shuffle=True, random_state=k),
                                     scoring="roc_auc", n_jobs=4).mean())
        print(f"{nombre}: media {np.mean(r):.3f}, mín {np.min(r):.3f}, máx {np.max(r):.3f} (esperado ≈ 0,50)")

print("\n" + "=" * 8, "E) Contexto del AUC del split interno (modelo lineal, 100 particiones 80/20)", "=" * 8)
aucs = []
for s in range(100):
    a, b, ya, yb = train_test_split(d, y, test_size=0.2, stratify=y, random_state=s)
    aucs.append(roc_auc_score(yb, preproc.construir_lineal().fit(a, ya).predict_proba(b)[:, 1]))
aucs = np.array(aucs)
print(f"media {aucs.mean():.3f}, sd {aucs.std():.3f}, p5 {np.percentile(aucs, 5):.3f}, mín {aucs.min():.3f}, máx {aucs.max():.3f}")
print(f"El split con semilla 42 usado en A) dio AUC {aucs[preproc.SEMILLA]:.3f}: es la peor de las 100 particiones; "
      f"NO es referencia de rendimiento. Referencia: media de las 100 particiones ({aucs.mean():.3f}) y CV 5x5 (≈0,719).")
