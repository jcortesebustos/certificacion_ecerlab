# Diccionario estimado (validado contra `data/dev.csv`, 2026-12-09)

Fuente sin diccionario oficial: lo siguiente es **supuesto del usuario + evidencia en desarrollo**, no verificado contra el origen. Contexto: establecimientos K-12 en Chile, ventana de un año en curso. Momento de predicción: "en cualquier momento", incluso posterior a mitad de año (sin columna de fecha).

| Columna | Significado | Evidencia en dev (n = 3.200) | Confianza |
|---|---|---|---|
| `id` | Identificador del alumno (1–4000) | 3.200 únicos tras eliminar 60 copias exactas | Alta |
| `gpa` | Promedio anual de todas las asignaturas, escala 1,0–7,0 (Chile) | min 1,76, máx 7,0, media 5,01; **69 filas = 7,0 exacto (tope/censura)**; 262 nulos | Media-alta |
| `attendance` | Fracción de asistencia (0–1) | 0,48–1,0; 193 filas = 1,0 (tope) | Alta |
| `failed_courses` | Asignaturas reprobadas (conteo 0–6) | 1.168 en 0; solo 2 en 6 | Alta |
| `study_hours` | Horas de estudio, probablemente por semana (unidad no verificada) | media 12,4; 17 > 40; máx 86,6; 65 = 0 (dropout 41,5 % en ese grupo: revisar en EDA) | Media |
| `scholarship` | Beca (0/1), vigente **antes** de la deserción | 33,8 % con beca | Alta (binaria); media (semántica y momento) |
| `family_income` | Ingreso mensual del grupo familiar en **pesos chilenos (CLP)** (definición del usuario) | min 100.000 (58 filas: **piso/censura**), mediana 892.811, p95 1,55 M | Media-alta (período mensual no verificado) |
| `activities` | Actividades extracurriculares (conteo 0–10) | mediana 2; 9 y 10 con 1 fila cada una | Media |
| `library_use` | Uso de biblioteca: cuántas veces usó la biblioteca, en rigor equivalente a horas (definición del usuario; **unidad y período no verificados**) | 0–4,17; 81 ceros | Media |
| `dropout` | Etiqueta: 1 = **abandona los estudios o se cambia de colegio** (dos eventos mezclados, no separables) | 24,8 % positivos | Alta (que sea la etiqueta); ventana temporal desconocida |

## Advertencias
- Topes/censura: `gpa` = 7,0, `attendance` = 1,0, `family_income` = 100.000. No son errores; hay que tenerlos presentes.
- `study_hours`: 9 filas > 60 horas; el límite plausible lo define el usuario.
- Las cifras del diccionario original pegado por el usuario venían de **todos los datos** (incluido el holdout): posible contaminación de exploración, a declarar como limitación.
- Fuga temporal y por grupo: **no verificables** (no hay fecha ni colegio).
