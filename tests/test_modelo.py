"""Tests del artefacto entregable (unittest). Se ejecutan con:  .venv/bin/python -m unittest discover -s tests -v
Variables de entorno SOLO para el arnés de roturas (tests/romper_modelo.py): MODELO_RUTA, SRC_DIR, OMITIR_HASH_MODELO.
Las métricas se RECALCULAN (CV 5x5 sobre dev) y se comparan con la ficha; nada se lee de un número escrito a mano.
"""
import hashlib
import json
import os
import sys
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("SRC_DIR", RAIZ / "src"))
sys.path.insert(0, str(SRC))
import preproc  # noqa: E402

PROHIBIDAS = ["dropout", "id"]  # lista LITERAL: etiqueta e identificador nunca son variables
VARIANTES = {"con_gpa": "modelo_desercion_con_gpa", "sin_gpa": "modelo_desercion_sin_gpa"}
VAR = os.environ.get("VARIANTE", "con_gpa")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cargar():
    base = VARIANTES[VAR]
    ficha = json.loads(Path(os.environ.get("FICHA_RUTA", RAIZ / "models" / f"{base}.json")).read_text(encoding="utf-8"))
    ruta = Path(os.environ.get("MODELO_RUTA", RAIZ / "models" / f"{base}.joblib"))
    return joblib.load(ruta), ficha, ruta


def ruta_ficha():
    return Path(os.environ.get("FICHA_RUTA", RAIZ / "models" / f"{VARIANTES[VAR]}.json"))


def dev():
    d = pd.read_csv(RAIZ / "data" / "dev.csv")
    return d.drop(columns=["id", "dropout"]), d["dropout"].to_numpy(), d


class TestArtefacto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        cls.m, cls.f, cls.ruta = cargar()
        cls.X, cls.y, cls.d = dev()
        cls.cols = list(cls.f["columnas_crudas_requeridas"])

    # --- integridad / hashes
    def test_hash_modelo(self):
        if os.environ.get("OMITIR_HASH_MODELO"):
            self.skipTest("arnés de roturas")
        self.assertEqual(sha(self.ruta), self.f["hashes_sha256"]["modelo.joblib"])

    def test_hash_codigo_y_datos(self):
        h = self.f["hashes_sha256"]
        self.assertEqual(sha(SRC / "preproc.py"), h["preproc.py"], "preproc.py cambió sin reentrenar")
        self.assertEqual(sha(RAIZ / "data" / "dev.csv"), h["dev.csv"])
        self.assertEqual(sha(RAIZ / "data" / "ANEXO_N1_dataset.csv"), h["dataset_original"])
        self.assertEqual(sha(RAIZ / "reports" / "holdout_ids.csv"), h["holdout_ids.csv"])

    # --- variables
    def test_variables_prohibidas_en_el_modelo(self):
        usadas = list(self.m.named_steps["limpieza"].kw_args["features"])
        for p in PROHIBIDAS:
            self.assertNotIn(p, usadas, f"variable prohibida en el modelo: {p}")
        self.assertEqual(sorted(usadas), sorted(self.cols), "las columnas del modelo no coinciden con la ficha")
        if VAR == "sin_gpa":
            self.assertNotIn("gpa", usadas)

    def test_columnas_transformadas_coinciden_con_ficha(self):
        self.assertEqual(list(self.m[:-1].get_feature_names_out()), self.f["columnas_modelo"])

    def test_indicadores_de_nulo_presentes(self):
        nombres = list(self.m[:-1].get_feature_names_out())
        for c in ("gpa", "attendance", "study_hours"):
            if c in self.cols:
                self.assertIn(f"missingindicator_{c}", nombres)

    def test_hiperparametros_declarados(self):
        lr = self.m.named_steps["modelo"]
        ref = preproc.construir_final(self.cols).named_steps["modelo"]
        self.assertEqual(lr.get_params(), ref.get_params(), "hiperparámetros distintos de la receta (C, max_iter, tol, solver…)")
        self.assertEqual(self.m.sha256_preproc_, sha(SRC / "preproc.py"), "sello sha256_preproc_ no coincide con preproc.py")
        self.assertEqual(lr.C, 1.0)
        self.assertIsNone(lr.class_weight)

    # --- holdout
    def test_holdout_disjunto(self):
        ids_h = set(pd.read_csv(RAIZ / "reports" / "holdout_ids.csv")["id"])
        self.assertEqual(len(ids_h), 800)
        self.assertTrue(ids_h.isdisjoint(set(self.d["id"])))
        self.assertTrue(self.d["id"].is_unique)
        self.assertEqual(len(self.d), 3200)

    # --- métricas recalculadas (CV 5x5 sobre dev, mismos folds de src/validacion.py)
    def test_metricas_recalculadas_coinciden_con_ficha(self):
        from sklearn.base import clone
        from sklearn.model_selection import RepeatedStratifiedKFold
        pr = np.zeros(5); n = len(self.y)
        P = np.zeros((5, n))
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        for i, (tr, te) in enumerate(cv.split(self.X, self.y)):
            mi = clone(self.m).fit(self.X.iloc[tr], self.y[tr])
            P[i // 5, te] = mi.predict_proba(self.X.iloc[te])[:, 1]
        met = self.f["metricas_calculadas_por_el_pipeline"]
        self.__class__.P = P
        self.assertAlmostEqual(np.mean([average_precision_score(self.y, p) for p in P]), met["PR_AUC_cv_fuera_de_fold"], delta=0.005)
        self.assertAlmostEqual(np.mean([roc_auc_score(self.y, p) for p in P]), met["AUC_cv_fuera_de_fold"], delta=0.005)
        self.assertAlmostEqual(np.mean([brier_score_loss(self.y, p) for p in P]), met["Brier_cv_fuera_de_fold"], delta=0.003)

    def _oof(self):
        if getattr(self.__class__, "P", None) is None:
            self.test_metricas_recalculadas_coinciden_con_ficha()
        return self.__class__.P

    def test_calibracion_global_y_corte(self):
        prom = self._oof().mean(axis=0)
        self.assertAlmostEqual(prom.mean(), self.y.mean(), delta=0.015, msg="probabilidad media vs tasa real")
        u = self.f["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"]["umbral_probabilidad"]
        self.assertAlmostEqual((prom >= u).mean(), 0.20, delta=0.01, msg="el corte ya no marca ≈ 20 %")

    def test_pendiente_de_calibracion(self):
        from sklearn.linear_model import LogisticRegression
        prom = np.clip(self._oof().mean(axis=0), 1e-6, 1 - 1e-6)
        z = np.log(prom / (1 - prom)).reshape(-1, 1)
        pend = LogisticRegression(C=1e6, max_iter=1000).fit(z, self.y).coef_[0][0]
        self.assertGreater(pend, 0.85)
        self.assertLess(pend, 1.15)

    def test_artefacto_es_reproducible_desde_el_codigo(self):
        """El artefacto entregado == reentrenar con el código vigente sobre dev (detecta etiqueta barajada, pocas filas, C distinto…)."""
        nuevo = preproc.construir_final(self.cols).fit(self.X[self.cols], self.y)  # receta vigente, no un clon del artefacto
        dif = np.abs(nuevo.predict_proba(self.X)[:, 1] - self.m.predict_proba(self.X)[:, 1]).max()
        self.assertLess(dif, 1e-6, f"el artefacto no sale de entrenar con todo dev (Δp máx {dif:.3g})")
        met = average_precision_score(self.y, self.m.predict_proba(self.X)[:, 1])
        piso = self.f["metricas_calculadas_por_el_pipeline"]["PR_AUC_cv_fuera_de_fold"] - 0.03
        self.assertGreater(met, piso, f"PR-AUC en dev del artefacto ({met:.3f}) bajo el piso de la ficha ({piso:.3f})")

    # --- fila cruda y robustez
    def _fila(self, **kw):
        base = {"gpa": 5.0, "attendance": 0.85, "failed_courses": 1, "study_hours": 12.0, "scholarship": 0,
                "family_income": 900000, "activities": 2, "library_use": 1.5}
        base.update(kw)
        return pd.DataFrame([{c: base[c] for c in self.X.columns}])

    def test_fila_cruda_formato_chileno_y_absurdos(self):
        p0 = self.m.predict_proba(self._fila())[0, 1]
        self.assertTrue(0 < p0 < 1)
        pt = self.m.predict_proba(self._fila(gpa="5,0", attendance="0,85", family_income="900.000"))[0, 1]
        self.assertAlmostEqual(p0, pt, places=9, msg="formato chileno (coma decimal, punto de miles) mal leído")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p_abs = self.m.predict_proba(self._fila(study_hours=999, family_income=1e12))[0, 1]
            p_nan = self.m.predict_proba(self._fila(study_hours=np.nan, family_income=np.nan))[0, 1]
        self.assertAlmostEqual(p_abs, p_nan, places=9, msg="un absurdo debe tratarse como dato faltante")
        self.assertTrue(any("fuera de rango" in str(x.message) for x in w), "no avisó de valores anulados")

    def test_nulos_y_texto_no_rompen(self):
        p = self.m.predict_proba(self._fila(gpa=np.nan, attendance="n/a", study_hours=None))[0, 1]
        self.assertTrue(np.isfinite(p) and 0 < p < 1)

    def test_falta_columna_falla_fuerte(self):
        with self.assertRaises(KeyError):
            self.m.predict_proba(self._fila().drop(columns=[self.cols[0]]))

    # --- monotonía (señales conocidas del EDA: más gpa/ingreso/beca/asistencia → menos riesgo; más reprobadas → más)
    def _barrido(self, col, vals):
        return [self.m.predict_proba(self._fila(**{col: v}))[0, 1] for v in vals]

    def test_monotonia_del_riesgo(self):
        if "gpa" in self.cols:
            p = self._barrido("gpa", [2.5, 4, 5.5, 6.8]); self.assertTrue(all(np.diff(p) < 0), f"gpa: {p}")
        p = self._barrido("failed_courses", [0, 1, 2, 4]); self.assertTrue(all(np.diff(p) > 0), f"failed_courses: {p}")
        p = self._barrido("family_income", [2e5, 6e5, 1.2e6, 2e6]); self.assertTrue(all(np.diff(p) < 0), f"family_income: {p}")
        p = self._barrido("study_hours", [2, 8, 14, 22]); self.assertTrue(all(np.diff(p) < 0), f"study_hours: {p}")
        p = self._barrido("scholarship", [0, 1]); self.assertTrue(p[1] < p[0], f"scholarship: {p}")
        p = self._barrido("attendance", [0.55, 0.7, 0.85, 1.0]); self.assertTrue(all(np.diff(p) < 0), f"attendance: {p}")

    # --- ficha
    def test_ficha_completa(self):
        for k in ("versiones", "hashes_sha256", "advertencias", "limitaciones", "metricas_calculadas_por_el_pipeline", "validacion"):
            self.assertTrue(self.f.get(k), f"ficha sin {k}")
        self.assertTrue(any("umbral" in a.lower() for a in self.f["advertencias"]))
        lim = " ".join(self.f["limitaciones"]).lower()
        for palabra in ("grupo", "temporal", "sintétic", "etiqueta", "diccionario", "equidad"):
            self.assertIn(palabra, lim, f"la ficha no declara la limitación «{palabra}»")
        self.assertGreaterEqual(len(self.f["limitaciones"]), 6)
        self.assertGreaterEqual(len(self.f["advertencias"]), 4)

    def test_reglas_congeladas_en_el_artefacto(self):
        """Las 5 reglas de rango del modelo, literales (definidas por el usuario) y coherentes con la ficha."""
        esperado = {"gpa": (1.0, 7.0), "attendance": (0.0, 1.0), "failed_courses": (0.0, 10.0),
                    "study_hours": (0.0, 40.0), "family_income": (0.0, 5_000_000.0)}
        r = self.m.named_steps["limpieza"].kw_args["rangos"]
        for c, (lo, hi) in esperado.items():
            if c in self.cols:
                self.assertEqual((float(r[c][0]), float(r[c][1])), (lo, hi), f"regla de rango alterada en el artefacto: {c}")
                self.assertEqual(list(map(float, self.f["reglas_limpieza"][c])), [lo, hi], f"ficha incoherente: {c}")

    def test_moda_de_beca_es_cero(self):
        imp = self.m.named_steps["prep"].named_transformers_["beca"]
        self.assertEqual(float(imp.statistics_[0]), 0.0)

    def test_ficha_coincide_con_el_modelo(self):
        """La ficha no puede falsificarse (aunque se recalcule su hash): coeficientes, intercepto, versiones, métricas y corte se contrastan."""
        lr = self.m.named_steps["modelo"]
        nom = list(self.m[:-1].get_feature_names_out())
        for k, v in zip(nom, lr.coef_[0]):
            self.assertAlmostEqual(self.f["coeficientes_estandarizados"][k], float(v), places=9, msg=f"coeficiente {k} de la ficha")
        self.assertAlmostEqual(self.f["intercepto"], float(lr.intercept_[0]), places=9)
        import platform, scipy, sklearn
        v = self.f["versiones"]
        self.assertEqual((v["python"], v["scikit-learn"], v["pandas"], v["numpy"], v["scipy"], v["joblib"]),
                         (platform.python_version(), sklearn.__version__, pd.__version__, np.__version__, scipy.__version__, joblib.__version__))
        prom = self._oof().mean(axis=0)
        c = self.f["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"]
        k = int(round(0.20 * len(prom)))
        self.assertAlmostEqual(float(np.round(np.sort(prom)[::-1][k - 1], 4)), c["umbral_probabilidad"], delta=2e-4, msg="umbral de la ficha")
        marc = prom >= c["umbral_probabilidad"]; tp = self.y[marc].sum()
        self.assertAlmostEqual(tp / marc.sum(), c["precision_dev"], delta=0.002)
        self.assertAlmostEqual(tp / self.y.sum(), c["recall_dev"], delta=0.002)
        self.assertAlmostEqual((tp / marc.sum()) / self.y.mean(), c["lift_dev"], delta=0.01)
        met = self.f["metricas_calculadas_por_el_pipeline"]
        self.assertAlmostEqual(float(np.mean([average_precision_score(self.y, p) for p in self._oof()])), met["PR_AUC_cv_fuera_de_fold"], delta=0.002)
        self.assertEqual(self.f["hashes_sha256"]["requirements.txt"], sha(RAIZ / "requirements.txt"))
        self.assertEqual(self.f["hashes_sha256"]["validacion.py"], sha(SRC / "validacion.py"))

    def test_ficha_con_hash_registrado(self):
        """La ficha no puede alterarse sin que falle: su sha256 está en models/SHA256SUMS."""
        sumas = dict(l.split("  ", 1)[::-1] for l in Path(os.environ.get("SUMAS_RUTA", RAIZ / "models" / "SHA256SUMS")).read_text().splitlines() if l.strip())
        nombre = f"{VARIANTES[VAR]}.json"
        self.assertEqual(sha(ruta_ficha()), sumas[nombre], "la ficha cambió respecto de models/SHA256SUMS")
        self.assertEqual(sha(RAIZ / "models" / "referencia_monitoreo.json"), sumas["referencia_monitoreo.json"])


if __name__ == "__main__":
    unittest.main()
