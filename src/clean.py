"""Etapa 2 - Limpieza (capa silver).

Cardio: duplicados y rangos fisiológicos.
UCI: categorías inválidas -> null, duplicados, target binario, descarte de columnas
casi vacías e imputación (mediana para numéricas, moda para categóricas).
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src import config
from src.quality import profile

UCI_CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def _data_cols(df: DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("_")]


def clean_cardio(df: DataFrame) -> tuple[DataFrame, dict]:
    removed = {}
    n = df.count()
    df = df.dropDuplicates(_data_cols(df))
    removed["duplicados"] = n - (n := df.count())

    for col, (lo, hi) in config.CARDIO_RANGES.items():
        df = df.filter(F.col(col).between(lo, hi))
        removed[f"{col} fuera de [{lo}, {hi}]"] = n - (n := df.count())

    df = df.filter(F.col("ap_lo") < F.col("ap_hi"))
    removed["diastólica >= sistólica"] = n - (n := df.count())
    return df, removed


def _mode(df: DataFrame, col: str):
    row = df.filter(F.col(col).isNotNull()).groupBy(col).count().orderBy(F.desc("count"), col).first()
    return row[col]


def clean_uci(df: DataFrame) -> tuple[DataFrame, dict]:
    removed = {}
    # 1. Valores fuera del dominio de cada categórica -> null (p. ej. ca = 9)
    for col, valid in config.UCI_VALID_CATEGORIES.items():
        df = df.withColumn(col, F.when(F.col(col).isin(valid), F.col(col)))
    # Colesterol o presión en 0 no son fisiológicos -> null
    for col in ("chol", "trestbps"):
        df = df.withColumn(col, F.when(F.col(col) > 0, F.col(col)))

    n = df.count()
    df = df.dropDuplicates(_data_cols(df))
    removed["duplicados"] = n - (n := df.count())

    # 2. Target 0-4 (grado de enfermedad) -> binario
    df = df.withColumn("target", (F.col("target") > 0).cast("int"))

    # 3. Descarte de columnas con demasiados nulos
    null_frac = df.select(
        [F.avg(F.col(c).isNull().cast("double")).alias(c) for c in _data_cols(df)]
    ).first().asDict()
    dropped = [c for c, v in null_frac.items() if v > config.MAX_NULL_FRACTION and c != "target"]
    df = df.drop(*dropped)

    # 4. Imputación
    imputed = {}
    for col in _data_cols(df):
        if col == "target" or df.filter(F.col(col).isNull()).count() == 0:
            continue
        if col in UCI_CONTINUOUS:
            value = df.approxQuantile(col, [0.5], 0.0)[0]
            method = "mediana"
        else:
            value = _mode(df, col)
            method = "moda"
        imputed[col] = {"metodo": method, "valor": value, "nulos": df.filter(F.col(col).isNull()).count()}
        df = df.fillna({col: value})
    return df, {"filas_eliminadas": removed, "columnas_descartadas": dropped, "imputacion": imputed}


def clean(spark: SparkSession, name: str) -> dict:
    df = spark.read.parquet(str(config.BRONZE / name))
    if name == "cardio":
        df, removed = clean_cardio(df)
        log = {"filas_eliminadas": removed, "columnas_descartadas": [], "imputacion": {}}
    else:
        df, log = clean_uci(df)
    df.write.mode("overwrite").parquet(str(config.SILVER / name))
    return profile(spark.read.parquet(str(config.SILVER / name)), name, "silver", {"limpieza": log})
