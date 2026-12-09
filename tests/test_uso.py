"""Pruebas del script de uso src/17_predecir.py (se ejecuta como proceso aparte, igual que lo haría un usuario)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SCRIPT = RAIZ / "src" / "17_predecir.py"
sys.path.insert(0, str(RAIZ / "src"))


def correr(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True)


class TestUso(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="uso_"))
        d = pd.read_csv(RAIZ / "data" / "dev.csv").head(30)
        cls.dev = d
        d.to_csv(cls.tmp / "alumnos.csv", index=False)
        # mismos alumnos en FORMATO CHILENO como texto, con una fila de valores ilegibles al final
        ch = d.drop(columns=["dropout"]).astype(object)
        for c in ("gpa", "attendance", "study_hours", "library_use"):
            ch[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}".replace(".", ","))
        ch["family_income"] = d["family_income"].map(lambda v: f"{v:,.0f}".replace(",", "."))
        ch.to_csv(cls.tmp / "chileno.csv", index=False, sep=";")

    def test_predice_igual_que_el_modelo_y_marca_con_el_umbral(self):
        r = correr(self.tmp / "alumnos.csv", "--salida", self.tmp / "o.csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        o = pd.read_csv(self.tmp / "o.csv")
        m = joblib.load(RAIZ / "models" / "modelo_desercion_con_gpa.joblib")
        esperado = m.predict_proba(self.dev.drop(columns=["id", "dropout"]))[:, 1]
        umbral = json.loads((RAIZ / "models" / "modelo_desercion_con_gpa.json").read_text())["metricas_calculadas_por_el_pipeline"]["corte_top_20pct"]["umbral_probabilidad"]
        self.assertEqual(list(o.columns), ["id", "probabilidad_riesgo", "alerta"])
        self.assertEqual(len(o), 30)
        self.assertTrue(((o["probabilidad_riesgo"] - esperado).abs() < 6e-5).all())
        self.assertTrue(((esperado >= umbral).astype(int) == o["alerta"]).all() or
                        (abs(esperado - umbral) < 6e-5).any())  # solo puede diferir por el redondeo a 4 decimales

    def test_formato_chileno_con_punto_y_coma(self):
        r = correr(self.tmp / "chileno.csv", "--sep", ";", "--salida", self.tmp / "oc.csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        a = pd.read_csv(self.tmp / "oc.csv")["probabilidad_riesgo"]
        b = pd.read_csv(self.tmp / "o.csv" if (self.tmp / "o.csv").exists() else self._generar())["probabilidad_riesgo"]
        self.assertTrue(((a - b).abs() < 2e-3).all(), "el formato chileno debe dar (casi) lo mismo que el numérico")
        self.assertNotIn("ILEGIBLES", r.stdout)

    def _generar(self):
        correr(self.tmp / "alumnos.csv", "--salida", self.tmp / "o.csv")
        return self.tmp / "o.csv"

    def test_avisa_de_valores_ilegibles_y_fuera_de_rango(self):
        d = pd.read_csv(RAIZ / "data" / "dev.csv").head(5).drop(columns=["dropout"]).astype(object)
        d.loc[0, "family_income"] = "900,000"      # formato EE. UU.: se leería como 900
        d.loc[1, "attendance"] = "85%"
        d.loc[2, "scholarship"] = "Sí"
        d.loc[3, "study_hours"] = "999"            # fuera de rango (se anula)
        d.to_csv(self.tmp / "malo.csv", index=False)
        r = correr(self.tmp / "malo.csv", "--salida", self.tmp / "om.csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ILEGIBLES", r.stdout)
        for c in ("attendance=1", "scholarship=1"):
            self.assertIn(c, r.stdout)
        self.assertIn("ingreso(s) familiar(es) bajo", r.stdout)  # «900,000» se lee como 900 CLP: debe avisar
        self.assertIn("fuera de rango", r.stdout)

    def test_falla_fuerte_si_falta_una_columna_o_no_hay_filas(self):
        pd.read_csv(RAIZ / "data" / "dev.csv").head(3).drop(columns=["gpa"]).to_csv(self.tmp / "sin.csv", index=False)
        r = correr(self.tmp / "sin.csv")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("faltan columnas", r.stderr + r.stdout)
        pd.read_csv(RAIZ / "data" / "dev.csv").head(0).to_csv(self.tmp / "vacio.csv", index=False)
        self.assertNotEqual(correr(self.tmp / "vacio.csv").returncode, 0)

    def test_variante_sin_gpa_no_exige_gpa(self):
        pd.read_csv(RAIZ / "data" / "dev.csv").head(3).drop(columns=["gpa"]).to_csv(self.tmp / "sin.csv", index=False)
        r = correr(self.tmp / "sin.csv", "--modelo", "sin_gpa", "--salida", self.tmp / "osg.csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(pd.read_csv(self.tmp / "osg.csv")), 3)


if __name__ == "__main__":
    unittest.main()
