# Predicción de enfermedad cardiovascular — Pipeline de Big Data

Proyecto final de **Herramientas de Big Data** (Universidad de La Sabana, prof. Hugo Franco).
Equipo: Santiago Bazzani, Juan David Henao, Pablo Boada Rozo.

Pipeline contenerizado y orquestado que limpia tres datasets clínicos (Cardio — Kaggle, 70.000
pacientes; Cleveland y Hungarian — UCI), entrena modelos de clasificación y publica los resultados
en un dashboard.

## Arquitectura

```
data/raw/*.csv
   │  Prefect flow "heart-disease-pipeline"
   ▼
[1] Ingesta   (PySpark)  → data/bronze/  Parquet, esquema tipado, faltantes (-9 / vacío) → null
[2] Limpieza  (PySpark)  → data/silver/  duplicados, rangos fisiológicos, target binario, imputación
[3] Features  (PySpark)  → data/gold/    IMC, presión de pulso, one-hot
[4] Modelado  (sklearn/XGBoost)  → MLflow   LogReg, Random Forest, XGBoost, MLP (CV 5 folds)
[5] Evaluación → reports/   métricas, ROC, SHAP, generalización Cleveland → Hungarian
   ▼
Dashboard Streamlit
```

| Servicio (docker-compose) | URL | Rol |
|---|---|---|
| `prefect-server` | http://localhost:4200 | Orquestación: estado de cada task, logs, reintentos |
| `mlflow` | http://localhost:5000 | Seguimiento de experimentos y modelos |
| `pipeline` | — | Ejecuta el flow (se ejecuta una vez y termina) |
| `dashboard` | http://localhost:8501 | Visualización de resultados y observabilidad |

## Ejecución

Requisito: Docker Desktop (≈ 4 GB de RAM asignados).

```bash
docker compose up --build
```

El pipeline tarda unos minutos. Cuando el contenedor `pipeline` termina (`exited with code 0`),
recargar el dashboard. Para volver a ejecutar solo el pipeline:

```bash
docker compose run --rm pipeline
```

Para apagar todo: `docker compose down` (agregar `-v` para borrar también el historial de Prefect y MLflow).

## Estructura

```
src/
  config.py     rutas, reglas de limpieza, semilla
  schemas.py    esquemas Spark explícitos de cada dataset
  spark.py      sesión de Spark (modo local)
  quality.py    perfilado de calidad por capa → reports/quality/*.json
  ingest.py     etapa 1 (bronze)
  clean.py      etapa 2 (silver)
  features.py   etapa 3 (gold)
  train.py      etapa 4 (modelos + MLflow)
  evaluate.py   etapa 5 (SHAP, generalización, figuras)
  flow.py       flow de Prefect que encadena todo
dashboard/app.py
data/raw/       datos originales
reports/        métricas, figuras y registro de ejecuciones (generados)
```

## Decisiones de datos

- **Cardio:** se eliminan duplicados y registros no fisiológicos (sistólica 70–250, diastólica 40–200,
  diastólica < sistólica, altura 120–220 cm, peso 30–200 kg). La edad ya viene en años.
- **UCI:** `-9` y celdas vacías → null; valores fuera del dominio (p. ej. `ca = 9`) → null; target
  0–4 → binario (0 = sano, 1–4 = enfermo); columnas con > 50 % de nulos se descartan
  (en Hungarian: `slope`, `ca`, `thal`); el resto se imputa (mediana / moda).
- **Selección de modelo:** búsqueda aleatoria de hiperparámetros con validación cruzada estratificada
  (5 folds, AUC-ROC). Se reportan accuracy, precisión, **recall (prioritaria)**, F1 y AUC.

*Ejercicio académico: los modelos no constituyen un sistema de diagnóstico clínico.*
