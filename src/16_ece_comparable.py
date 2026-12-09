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
    eh = h[var]["holdout"]["ECE"]
    completos, medias, p95s, probs = [], [], [], []
    for r in range(oof[clave].shape[0]):  # las 5 repeticiones de la CV (la ficha usa la media de las 5)
        p = oof[clave][r]
        completos.append(ece(y, p))
        sub = np.array([ece(y[i], p[i]) for i in (rng.choice(len(y), 800, replace=False) for _ in range(1000))])
        medias.append(sub.mean()); p95s.append(np.percentile(sub, 95)); probs.append((sub >= eh).mean())
    print(f"{clave}: ECE dev n=3.200 (media de 5 repeticiones) = {np.mean(completos):.4f} [rep 0: {completos[0]:.4f}] | dev en submuestras n=800: "
          f"media {np.mean(medias):.4f}, p95 {np.mean(p95s):.4f} | holdout n=800 = {eh:.4f} → P(sub ≥ holdout) por repetición: "
          + ", ".join(f"{v:.3f}" for v in probs) + f" (supera el p95 en {sum(v < 0.05 for v in probs)} de 5)")
