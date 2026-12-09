# Monitoreo y mejora continua (producción)
Referencia: `models/referencia_monitoreo.json` (deciles de dev, tasa base 0,248, sha256 del dev). Script: `src/14_monitoreo.py`.

| Qué | Cómo | Alerta | Acción |
|---|---|---|---|
| Deriva por variable | PSI vs deciles de dev (nulos = categoría), **solo con n ≥ 500 alumnos por ventana** (con n = 100 hay falsa alarma > 0,10 en el 91 % de las muestras de dev; con n = 200, 11 %) | 0,10–0,25 revisar · > 0,25 deriva | Investigar origen (cambio de escala/captura); si persiste, reentrenar |
| Tasa base | Deserción observada con n ≥ 500 | Fuera de p0 ± (2·EE + 0,02) (n=500: [0,189; 0,307]) | Recalibrar el intercepto (Platt) |
| Calibración | Prob. media predicha vs tasa observada (≥ 1.000 desenlaces) | Diferencia > 0,03 o Brier +0,02 | Recalibrar o reentrenar |
| Rendimiento | PR-AUC trimestral cuando haya desenlaces | < 0,40 (dev 0,46) | Reentrenar |
| Equidad | Marcados y recall por tramo de ingreso y beca | Cambio de la brecha Q1–Q5 > 10 pts | Revisar con el equipo de política |
| Valores anulados | Recuento del `UserWarning` de limpieza | > 1 % de filas | Revisar el origen de los datos |

Limitaciones del monitoreo: `failed_courses` tiene solo 3 categorías (no detecta derivas por encima de 2); el PSI no ve entradas mal formateadas (se imputan en silencio): contar aparte los valores no leídos. El piso de PR-AUC 0,40 se fijó **después** de ver el holdout (≈ 2 EE bajo la referencia de dev); es un criterio operativo, no una cifra validada.

Versionado: cada reentrenamiento crea un artefacto nuevo (hash del dataset, ficha propia, tests); el anterior no se sobrescribe. El umbral es una probabilidad fija: no recalcular percentiles sobre datos nuevos. Validar el sistema contra el desenlace real del año siguiente antes de decidir recursos con él.
