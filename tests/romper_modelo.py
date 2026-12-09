"""Arnés de roturas: inyecta fallas a propósito y verifica que AL MENOS UN test falle (los tests deben detectarlas).
Prueba AMBAS variantes. Uso:  .venv/bin/python tests/romper_modelo.py   (escribe solo en un directorio temporal; no toca models/)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402

warnings.simplefilter("ignore")
COLS = {"con_gpa": ["gpa", "family_income", "failed_courses", "study_hours", "scholarship", "attendance"],
        "sin_gpa": ["family_income", "failed_courses", "study_hours", "scholarship", "attendance"]}
d = pd.read_csv(RAIZ / "data" / "dev.csv")
y = d["dropout"].to_numpy()
X = d.drop(columns=["dropout"])  # conserva id a propósito (rotura «variable prohibida»)
Xs = X.drop(columns=["id"])
tmp = Path(tempfile.mkdtemp(prefix="roturas_"))


def correr(var, nombre, modelo=None, src=None, ficha=None, hash_modelo=False, sumas=None):
    env = dict(os.environ, VARIANTE=var)
    if not hash_modelo:
        env["OMITIR_HASH_MODELO"] = "1"
    if modelo is not None:
        ruta = tmp / f"{var}_{nombre}.joblib"
        joblib.dump(modelo, ruta)
        env["MODELO_RUTA"] = str(ruta)
    if src is not None:
        env["SRC_DIR"] = str(src)
    if ficha is not None:
        env["FICHA_RUTA"] = str(ficha)
    if sumas is not None:
        env["SUMAS_RUTA"] = str(sumas)
    r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", str(RAIZ / "tests"), "-p", "test_modelo.py"],
                       capture_output=True, text=True, env=env, cwd=str(tmp))
    return sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+)", r.stderr, re.M)))


def fit(cols, C=1.0, **kw):
    return preproc.construir_final(cols, C=C).fit(Xs[cols], y)


def roturas(var):
    cols = COLS[var]
    rng = np.random.default_rng(0)
    R = {}
    R["etiqueta barajada"] = preproc.construir_final(cols).fit(Xs, rng.permutation(y))
    R["solo 100 filas"] = preproc.construir_final(cols).fit(Xs.iloc[:100], y[:100])
    R["regularización extrema (C=1e-6)"] = preproc.construir_final(cols, C=1e-6).fit(Xs, y)
    R["regularización nula (C=1e6)"] = preproc.construir_final(cols, C=1e6).fit(Xs, y)
    ant = preproc.CON_NULOS
    preproc.CON_NULOS = ()
    R["sin indicadores de nulo"] = preproc.construir_final(cols).fit(Xs, y)
    preproc.CON_NULOS = ant
    R["variable prohibida (id)"] = preproc.construir_final(cols + ["id"]).fit(X, y)
    R["fuga: la etiqueta como feature"] = preproc.construir_final(cols + ["dropout"]).fit(d, y)
    m = preproc.construir_final(cols)
    m.named_steps["modelo"].set_params(class_weight="balanced")
    R["pesos 'balanced'"] = m.fit(Xs, y)
    m = preproc.construir_final(cols).fit(Xs, y)
    nom = list(m[:-1].get_feature_names_out())
    m.named_steps["modelo"].coef_[0][nom.index("family_income")] *= -1
    R["signo de family_income invertido"] = m
    m = preproc.construir_final(cols).fit(Xs, y)
    m.named_steps["modelo"].intercept_ += 0.5
    R["intercepto desplazado +0,5"] = m
    m = preproc.construir_final(cols).fit(Xs, y)
    m.named_steps["modelo"].coef_[0] = np.roll(m.named_steps["modelo"].coef_[0], 1)
    R["coeficientes permutados"] = m
    # reglas de rango alteradas DENTRO del artefacto (el revisor mostró que antes no se detectaban)
    for c, nuevo in (("attendance", (0.0, 100.0)), ("failed_courses", (0.0, 1000.0)), ("family_income", (0.0, 5e9))):
        m = preproc.construir_final(cols).fit(Xs, y)
        m.named_steps["limpieza"].kw_args["rangos"][c] = nuevo
        R[f"regla de rango alterada: {c}"] = m
    if "gpa" in cols:
        m = preproc.construir_final(cols).fit(Xs, y)
        m.named_steps["limpieza"].kw_args["rangos"]["gpa"] = (1.0, 70.0)
        R["regla de rango alterada: gpa"] = m
    m = preproc.construir_final(cols).fit(Xs, y)
    m.named_steps["prep"].named_transformers_["beca"].statistics_[0] = 1.0
    R["moda de beca alterada (0→1)"] = m
    return R


def main():
    ok_total = True
    for var in COLS:
        print(f"\n===== {var} =====")
        base = correr(var, "sano", joblib.load(RAIZ / "models" / f"modelo_desercion_{var}.joblib"))
        print(f"Control (modelo real): tests que fallan = {base or 'ninguno'}")
        assert not base, "el control debe pasar"
        print(f"{'Rotura':44} Tests que la detectan")
        for nombre, mod in roturas(var).items():
            f = correr(var, re.sub(r"\W+", "_", nombre), modelo=mod)
            ok_total &= bool(f)
            print(f"{nombre:44} {'✔ ' + ', '.join(f)[:105] if f else '✘ NO DETECTADA'}")
        cp = tmp / f"src_roto_{var}"
        shutil.copytree(RAIZ / "src", cp, ignore=shutil.ignore_patterns("__pycache__"))
        (cp / "preproc.py").write_text((cp / "preproc.py").read_text().replace('"study_hours": (0.0, 40.0)', '"study_hours": (0.0, 400.0)'))
        f = correr(var, "codigo", src=cp)
        ok_total &= bool(f); print(f"{'código cambiado sin reentrenar':44} {'✔ ' + ', '.join(f)[:105] if f else '✘ NO DETECTADA'}")
        corrupto = tmp / f"corrupto_{var}.joblib"
        shutil.copy(RAIZ / "models" / f"modelo_desercion_{var}.joblib", corrupto)
        with open(corrupto, "ab") as fh:
            fh.write(b"0")
        env = dict(os.environ, VARIANTE=var, MODELO_RUTA=str(corrupto))
        r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", str(RAIZ / "tests"), "-p", "test_modelo.py"], capture_output=True, text=True, env=env, cwd=str(tmp))
        f = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+)", r.stderr, re.M)))
        ok_total &= bool(f); print(f"{'artefacto alterado (hash)':44} {'✔ ' + ', '.join(f)[:105] if f else '✘ NO DETECTADA'}")
        j = json.loads((RAIZ / "models" / f"modelo_desercion_{var}.json").read_text())
        for etiqueta, mut in (("ficha: umbral alterado", lambda j: j["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"].update(umbral_probabilidad=0.37)),
                              ("ficha: limitaciones vaciadas", lambda j: j.update(limitaciones=["grupo"])),
                              ("ficha: coeficiente falsificado", lambda j: j["coeficientes_estandarizados"].update({k: 9.9 for k in list(j["coeficientes_estandarizados"])[:1]}))):
            jj = json.loads(json.dumps(j)); mut(jj)
            fp = tmp / f"ficha_{var}_{abs(hash(etiqueta))}.json"
            fp.write_text(json.dumps(jj, indent=2, ensure_ascii=False), encoding="utf-8")
            f = correr(var, "ficha", ficha=fp, hash_modelo=True)
            ok_total &= bool(f); print(f"{etiqueta:44} {'✔ ' + ', '.join(f)[:105] if f else '✘ NO DETECTADA'}")
        # ficha falsificada Y con su hash recalculado en SHA256SUMS: debe detectarla el contraste ficha↔modelo
        import hashlib
        k0 = list(j["coeficientes_estandarizados"])[0]
        muts = {"coeficiente falsificado": lambda x: x["coeficientes_estandarizados"].update({k0: 9.9}),
                "intercepto = 0": lambda x: x.update(intercepto=0.0),
                "umbral 0,365": lambda x: x["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"].update(umbral_probabilidad=0.365),
                "precisión inflada": lambda x: x["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"].update(precision_dev=0.70),
                "PR-AUC inflada": lambda x: x["metricas_calculadas_por_el_pipeline"].update(PR_AUC_cv_fuera_de_fold=0.60),
                "versión de sklearn falsa": lambda x: x["versiones"].update({"scikit-learn": "0.0.1"}),
                "hash de requirements falso": lambda x: x["hashes_sha256"].update({"requirements.txt": "0" * 64})}
        for etiqueta, mut in muts.items():
            jj = json.loads(json.dumps(j)); mut(jj)
            fp = tmp / f"ficha2_{var}_{abs(hash(etiqueta))}.json"
            fp.write_text(json.dumps(jj, indent=2, ensure_ascii=False), encoding="utf-8")
            sm = tmp / f"sumas_{var}_{abs(hash(etiqueta))}"
            lineas = []
            for l in (RAIZ / "models" / "SHA256SUMS").read_text().splitlines():
                h, n = l.split("  ", 1)
                lineas.append(f"{hashlib.sha256(fp.read_bytes()).hexdigest() if n == f'modelo_desercion_{var}.json' else h}  {n}")
            sm.write_text("\n".join(lineas) + "\n")
            f = correr(var, "ficha2", ficha=fp, hash_modelo=True, sumas=sm)
            ok_total &= bool(f); print(f"{'ficha (hash recalculado): ' + etiqueta:44} {'✔ ' + ', '.join(f)[:105] if f else '✘ NO DETECTADA'}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nRESULTADO:", "todas las roturas fueron detectadas" if ok_total else "HAY ROTURAS SIN DETECTAR")
    sys.exit(0 if ok_total else 1)


if __name__ == "__main__":
    main()
