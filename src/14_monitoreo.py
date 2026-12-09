"""Fase 13 — Monitoreo en producción: referencia de distribuciones (dev), PSI por variable y tasa base.
Genera models/referencia_monitoreo.json y demuestra los umbrales con (a) dos mitades aleatorias de dev (debe dar PSI≈0)
y (b) desplazamientos sintéticos conocidos (debe alertar). NO usa el holdout.

Criterios (declarados; ajustar con el equipo de operación):
  PSI < 0,10 estable · 0,10–0,25 alerta (revisar) · > 0,25 deriva (no usar sin recalibrar/reentrenar).
  Tasa base: con n ≥ 500 alumnos con desenlace observado, si queda fuera de [p0 ± 2·√(p0(1−p0)/n) ± 0,02] → recalibrar.
  Calibración: con ≥ 1.000 desenlaces, si |prob. media predicha − tasa observada| > 0,03 o Brier empeora > 0,02 → recalibrar (Platt) o reentrenar.
  Rendimiento: PR-AUC trimestral < 0,40 (referencia dev 0,46; piso definido con dev, ≈ 2 EE bajo la referencia) → reentrenar.
  Versionado: cada reentrenamiento genera un artefacto NUEVO con sha256 del dataset y ficha propia; el anterior no se sobrescribe.
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import preproc  # noqa: E402
import validacion as V  # noqa: E402

CONT = ["gpa", "attendance", "study_hours", "family_income", "failed_courses"]
BINARIA = ["scholarship"]


def psi(ref_cortes, ref_frac, x, miles=False):
    """PSI = Σ (a−e)·ln(a/e) con cortes de deciles de referencia; los nulos son su propia categoría.
    Si `x` trae texto (formato chileno «5,0», «$900.000») se lee con la misma regla que el modelo (`miles=True` en family_income).
    Usar con n ≥ 500: con n = 100 una variable supera 0,10 por azar en el 91 % de las muestras de dev (revisión independiente)."""
    x = np.asarray([preproc._parsear(v, miles) for v in x] if np.asarray(x).dtype == object else x, float)
    nulo = np.isnan(x)
    cont = np.digitize(x[~nulo], ref_cortes[1:-1])
    act = np.append(np.bincount(cont, minlength=len(ref_frac) - 1) / len(x), nulo.mean())
    e = np.clip(np.asarray(ref_frac), 1e-4, None)
    a = np.clip(act, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def referencia(d):
    ref = {}
    for c in CONT:
        x = d[c].astype(float)
        cortes = np.unique(np.nanquantile(x, np.linspace(0, 1, 11)))
        cortes[0], cortes[-1] = -np.inf, np.inf
        cont = np.digitize(x.dropna(), cortes[1:-1])
        frac = np.append(np.bincount(cont, minlength=len(cortes) - 1) / len(x), x.isna().mean())
        ref[c] = {"cortes": [None if np.isinf(v) else float(v) for v in cortes], "fracciones": [float(v) for v in frac]}
    for c in BINARIA:
        ref[c] = {"cortes": [None, 0.5, None], "fracciones": [float((d[c] == 0).mean()), float((d[c] == 1).mean()), 0.0]}
    return ref


def cargar_ref(ref, c):
    cortes = np.array([-np.inf if v is None and i == 0 else (np.inf if v is None else v) for i, v in enumerate(ref[c]["cortes"])], float)
    return cortes, ref[c]["fracciones"]


def main():
    warnings.simplefilter("ignore")
    d = V.cargar_dev()
    ref = referencia(d)
    sal = {"fuente": "data/dev.csv", "sha256_dev": hashlib.sha256((RAIZ / "data" / "dev.csv").read_bytes()).hexdigest(),
           "tasa_base_dev": float(d[V.TARGET].mean()), "n_dev": len(d), "variables": ref,
           "criterios": {"PSI_estable": 0.10, "PSI_deriva": 0.25, "tasa_base": "fuera de p0 ± (2·EE + 0,02) con n ≥ 500",
                         "calibracion": "|p media − tasa| > 0,03 con ≥ 1.000 desenlaces", "PR_AUC_piso": 0.40}}
    (RAIZ / "models").mkdir(exist_ok=True)
    (RAIZ / "models" / "referencia_monitoreo.json").write_text(json.dumps(sal, indent=1, ensure_ascii=False), encoding="utf-8")
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(d))
    a, b = d.iloc[idx[:1600]], d.iloc[idx[1600:]]
    print("PSI por variable (referencia = dev completo)")
    print(f"{'variable':16} {'mitad A vs ref':>15} {'mitad B vs ref':>15} {'gpa−0,5 / ingreso×0,7 / horas×1,5':>36}")
    for c in CONT + BINARIA:
        cortes, frac = cargar_ref(ref, c)
        sh = d[c].astype(float).copy()
        if c == "gpa": sh = sh - 0.5
        if c == "family_income": sh = sh * 0.7
        if c == "study_hours": sh = sh * 1.5
        print(f"{c:16} {psi(cortes, frac, a[c]):15.4f} {psi(cortes, frac, b[c]):15.4f} {psi(cortes, frac, sh):36.4f}")
    p0 = d[V.TARGET].mean()
    for n in (500, 2000):
        print(f"Tasa base: con n={n} la banda de no-alerta es [{p0 - 2*np.sqrt(p0*(1-p0)/n) - 0.02:.3f}; {p0 + 2*np.sqrt(p0*(1-p0)/n) + 0.02:.3f}] (p0={p0:.3f})")
    print("Referencia guardada en models/referencia_monitoreo.json")


if __name__ == "__main__":
    main()
