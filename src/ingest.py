"""Etapa 1 - Ingesta (capa bronze).

Lee los CSV crudos con esquema explícito, normaliza los códigos de faltante
(celdas vacías y -9 en UCI) a null, agrega metadatos de linaje y guarda en Parquet.
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src import config
from src.quality import profile
from src.schemas import SCHEMAS


def read_raw(spark: SparkSession, name: str) -> DataFrame:
    path = str(config.RAW / config.DATASETS[name])
    return (
        spark.read.option("header", True)
        .option("mode", "FAILFAST")  # si una fila no cumple el esquema, la ingesta falla
        .schema(SCHEMAS[name])
        .csv(path)
    )


def normalize_missing(df: DataFrame, name: str) -> DataFrame:
    """En UCI el faltante viene como -9 (Hungarian) o vacío (Cleveland)."""
    if name not in config.UCI:
        return df
    for c in df.columns:
        df = df.withColumn(c, F.when(F.col(c) == config.UCI_MISSING_CODE, None).otherwise(F.col(c)))
    return df


def ingest(spark: SparkSession, name: str) -> dict:
    df = read_raw(spark, name)
    df = normalize_missing(df, name)
    df = (
        df.withColumn("_source", F.lit(config.DATASETS[name]))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    df.write.mode("overwrite").parquet(str(config.BRONZE / name))
    return profile(spark.read.parquet(str(config.BRONZE / name)), name, "bronze")
