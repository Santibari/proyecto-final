"""Orquestación del pipeline con Prefect.

ingest -> clean -> features -> train -> evaluate

Cada etapa es una task con reintentos y logs visibles en la UI de Prefect
(http://localhost:4200). Además se guarda un registro de ejecución en
reports/pipeline_runs.json que el dashboard muestra como panel de observabilidad.
"""
import json
import time
from datetime import datetime, timezone

from prefect import flow, get_run_logger, task

from src import config


def _record(stage: str, dataset: str | None, t0: float, info: dict | None = None) -> dict:
    return {"stage": stage, "dataset": dataset, "seconds": round(time.time() - t0, 2),
            "rows": (info or {}).get("rows"), "status": "ok"}


@task(name="ingesta-bronze", retries=2, retry_delay_seconds=5)
def ingest_task(name: str) -> dict:
    from src.ingest import ingest
    from src.spark import get_spark
    t0 = time.time()
    info = ingest(get_spark(), name)
    get_run_logger().info(f"[bronze] {name}: {info['rows']} filas, nulos={sum(info['nulls'].values())}")
    return _record("1_ingesta", name, t0, info)


@task(name="limpieza-silver", retries=2, retry_delay_seconds=5)
def clean_task(name: str) -> dict:
    from src.clean import clean
    from src.spark import get_spark
    t0 = time.time()
    info = clean(get_spark(), name)
    log = info["limpieza"]
    get_run_logger().info(
        f"[silver] {name}: {info['rows']} filas | eliminadas={log['filas_eliminadas']} | "
        f"descartadas={log['columnas_descartadas']} | imputadas={list(log['imputacion'])}")
    return _record("2_limpieza", name, t0, info)


@task(name="features-gold", retries=2, retry_delay_seconds=5)
def features_task(name: str) -> dict:
    from src.features import build_features
    from src.spark import get_spark
    t0 = time.time()
    info = build_features(get_spark(), name)
    get_run_logger().info(f"[gold] {name}: {info['rows']} filas, {len(info['features'])} variables")
    return _record("3_features", name, t0, info)


@task(name="modelado-mlflow")
def train_task() -> dict:
    from src.train import train_all
    t0 = time.time()
    logger = get_run_logger()
    res = train_all(logger.info)
    return _record("4_modelado", None, t0, {"rows": len(res)})


@task(name="evaluacion-shap-generalizacion")
def evaluate_task() -> dict:
    from src.evaluate import evaluate_all
    t0 = time.time()
    evaluate_all(get_run_logger().info)
    return _record("5_evaluacion", None, t0)


@flow(name="heart-disease-pipeline", log_prints=True)
def heart_pipeline() -> list[dict]:
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    stages = []
    for name in config.DATASETS:  # las etapas Spark de cada dataset son independientes
        stages.append(ingest_task(name))
        stages.append(clean_task(name))
        stages.append(features_task(name))
    stages.append(train_task())
    stages.append(evaluate_task())

    from src.spark import get_spark
    get_spark().stop()

    run = {"started_at": started, "total_seconds": round(time.time() - t0, 1), "stages": stages}
    log_file = config.REPORTS / "pipeline_runs.json"
    history = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    history.append(run)
    log_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    get_run_logger().info(f"Pipeline completo en {run['total_seconds']} s")
    return stages


if __name__ == "__main__":
    heart_pipeline()
