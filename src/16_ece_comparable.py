"""ECE comparable: el ECE se infla al bajar n. Compara el ECE del holdout (n=800) con el de dev en SUBMUESTRAS de n=800
(predicciones fuera de fold de dev, 1.000 submuestras sin reemplazo). No usa filas del holdout (solo lee holdout_resultado.json)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import validacion as V  # noqa: E402


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    return float((g.size() / len(y) * (g["p"].mean() - g["y"].mean()).abs()).sum())


d = V.cargar_dev()
y = d[V.TARGET].to_numpy()
oof = np.load(RAIZ / "reports" / "oof" / "fase11_modelos_oof.npz")
h = json.loads((RAIZ / "reports" / "holdout_resultado.json").read_text())
rng = np.random.default_rng(42)
for clave, var in (("M1", "con_gpa"), ("M2", "sin_gpa")):
    p = oof[clave][0]
    completo = ece(y, p)
    sub = np.array([ece(y[i], p[i]) for i in (rng.choice(len(y), 800, replace=False) for _ in range(1000))])
    eh = h[var]["holdout"]["ECE"]
    print(f"{clave}: ECE dev n=3.200 = {completo:.4f} | dev en submuestras n=800: media {sub.mean():.4f}, p5 {np.percentile(sub, 5):.4f}, "
          f"p95 {np.percentile(sub, 95):.4f} | holdout n=800 = {eh:.4f} → P(sub ≥ holdout) = {(sub >= eh).mean():.3f}")
