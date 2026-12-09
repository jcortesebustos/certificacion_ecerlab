"""PASO 00 — Reservar el holdout (solo ids) ANTES de cualquier EDA o modelo.

Decisiones aprobadas por el usuario (2026-12-09):
  - Eliminar copias exactas (conservar la primera aparición) -> alumnos únicos.
  - Holdout 20 %, estratificado por `dropout`, semilla fija 42, se guardan solo ids.

NO REEJECUTAR: si `reports/holdout_ids.csv` existe, el script se niega a correr.
Regenerar el holdout invalidaría toda la evidencia posterior.
Salidas:
  reports/holdout_ids.csv   solo la columna `id` del holdout
  data/dev.csv              desarrollo (única fuente para EDA y modelos)
  reports/paso00.json       hashes, conteos y semilla
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "ANEXO_N1_dataset.csv"
HOLDOUT = RAIZ / "reports" / "holdout_ids.csv"
DEV = RAIZ / "data" / "dev.csv"
META = RAIZ / "reports" / "paso00.json"
SEMILLA, FRACCION, TARGET = 42, 0.20, "dropout"


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def main() -> None:
    # Protección reforzada: basta que exista CUALQUIER artefacto del paso para abortar,
    # de modo que borrar solo `holdout_ids.csv` no permita regenerar el holdout.
    existentes = [p for p in (HOLDOUT, DEV, META) if p.exists()]
    if existentes:
        sys.exit("ABORTADO: el PASO 00 ya se ejecutó (existen: "
                 + ", ".join(p.name for p in existentes) + "). El holdout no se regenera.")
    (RAIZ / "reports").mkdir(exist_ok=True)

    crudo = pd.read_csv(CSV)
    unico = crudo.drop_duplicates(keep="first").reset_index(drop=True)
    assert unico["id"].is_unique, "quedan ids repetidos con filas distintas"
    assert unico[TARGET].notna().all(), "etiqueta con nulos"

    dev, hold = train_test_split(
        unico, test_size=FRACCION, stratify=unico[TARGET], random_state=SEMILLA
    )
    assert set(dev["id"]).isdisjoint(hold["id"])

    hold[["id"]].sort_values("id").to_csv(HOLDOUT, index=False)
    dev.sort_values("id").to_csv(DEV, index=False)

    meta = {
        "semilla": SEMILLA,
        "fraccion_holdout": FRACCION,
        "filas_crudas": len(crudo),
        "copias_exactas_eliminadas": len(crudo) - len(unico),
        "alumnos_unicos": len(unico),
        "n_dev": len(dev),
        "n_holdout": len(hold),
        "prevalencia_dev": round(float(dev[TARGET].mean()), 4),
        "prevalencia_holdout": round(float(hold[TARGET].mean()), 4),
        "sha256_dataset_original": sha256(CSV),
        "sha256_holdout_ids": sha256(HOLDOUT),
        "sha256_dev": sha256(DEV),
    }
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
