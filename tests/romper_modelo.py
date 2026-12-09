"""Arnés de roturas: inyecta fallas a propósito y verifica que AL MENOS UN test falle (los tests deben detectarlas).
Uso:  .venv/bin/python tests/romper_modelo.py      (escribe solo en un directorio temporal; no toca models/)
"""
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
COLS = ["gpa", "family_income", "failed_courses", "study_hours", "scholarship", "attendance"]
d = pd.read_csv(RAIZ / "data" / "dev.csv")
y = d["dropout"].to_numpy()
X = d.drop(columns=["dropout"])  # conserva id a propósito (para la rotura «variable prohibida»)
Xs = X.drop(columns=["id"])
tmp = Path(tempfile.mkdtemp(prefix="roturas_"))


def correr(nombre, modelo=None, src=None):
    env = dict(os.environ, OMITIR_HASH_MODELO="1")
    if modelo is not None:
        ruta = tmp / f"{nombre}.joblib"
        joblib.dump(modelo, ruta)
        env["MODELO_RUTA"] = str(ruta)
    if src is not None:
        env["SRC_DIR"] = str(src)
    r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", str(RAIZ / "tests")],
                       capture_output=True, text=True, env=env, cwd=str(tmp))
    fallos = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+)", r.stderr, re.M)))
    return fallos


def main():
    base = correr("sano", joblib.load(RAIZ / "models" / "modelo_desercion_con_gpa.joblib"))
    print(f"Control (modelo real, sin hash del modelo): tests que fallan = {base or 'ninguno'}")
    assert not base, "el control debe pasar"
    rng = np.random.default_rng(0)
    roturas = {}
    roturas["etiqueta barajada"] = preproc.construir_final(COLS).fit(Xs, rng.permutation(y))
    roturas["solo 100 filas"] = preproc.construir_final(COLS).fit(Xs.iloc[:100], y[:100])
    roturas["regularización extrema (C=1e-6)"] = preproc.construir_final(COLS, C=1e-6).fit(Xs, y)
    roturas["regularización nula (C=1e6, sobreajuste)"] = preproc.construir_final(COLS, C=1e6).fit(Xs, y)
    ant = preproc.CON_NULOS
    preproc.CON_NULOS = ()
    roturas["sin indicadores de nulo"] = preproc.construir_final(COLS).fit(Xs, y)
    preproc.CON_NULOS = ant
    roturas["variable prohibida (id) como feature"] = preproc.construir_final(COLS + ["id"]).fit(X, y)
    roturas["fuga: la etiqueta como feature"] = preproc.construir_final(COLS + ["dropout"]).fit(d, y)
    roturas["entrenado con pesos 'balanced'"] = preproc.construir_final(COLS)
    roturas["entrenado con pesos 'balanced'"].named_steps["modelo"].set_params(class_weight="balanced")
    roturas["entrenado con pesos 'balanced'"].fit(Xs, y)
    m = preproc.construir_final(COLS).fit(Xs, y)
    m.named_steps["modelo"].coef_[0][list(m[:-1].get_feature_names_out()).index("gpa")] *= -1
    roturas["signo de gpa invertido"] = m
    ok = True
    print(f"\n{'Rotura':46} {'Tests que la detectan'}")
    for nombre, mod in roturas.items():
        f = correr(re.sub(r"\W+", "_", nombre), modelo=mod)
        ok &= bool(f)
        print(f"{nombre:46} {'✔ ' + ', '.join(f) if f else '✘ NO DETECTADA'}")
    # código cambiado sin reentrenar: copia de src con un máximo de negocio alterado
    cp = tmp / "src_roto"
    shutil.copytree(RAIZ / "src", cp, ignore=shutil.ignore_patterns("__pycache__"))
    t = (cp / "preproc.py").read_text().replace('"study_hours": (0.0, 40.0)', '"study_hours": (0.0, 400.0)')
    (cp / "preproc.py").write_text(t)
    f = correr("codigo", src=cp)
    ok &= bool(f)
    print(f"{'código cambiado sin reentrenar (preproc.py)':46} {'✔ ' + ', '.join(f) if f else '✘ NO DETECTADA'}")
    # hash del modelo: archivo alterado
    corrupto = tmp / "corrupto.joblib"
    shutil.copy(RAIZ / "models" / "modelo_desercion_con_gpa.joblib", corrupto)
    with open(corrupto, "ab") as fh:
        fh.write(b"0")
    env = dict(os.environ, MODELO_RUTA=str(corrupto))
    r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", str(RAIZ / "tests")], capture_output=True, text=True, env=env, cwd=str(tmp))
    f = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+)", r.stderr, re.M)))
    ok &= bool(f)
    print(f"{'artefacto alterado (hash)':46} {'✔ ' + ', '.join(f) if f else '✘ NO DETECTADA'}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nRESULTADO:", "todas las roturas fueron detectadas" if ok else "HAY ROTURAS SIN DETECTAR")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
