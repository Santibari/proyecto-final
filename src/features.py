"""Etapa 3 - Ingeniería de variables (capa gold).

Cardio: IMC, presión de pulso, género binario.
UCI: one-hot de categóricas nominales (nivel base omitido) con niveles fijos para
que Cleveland y Hungarian tengan exactamente las mismas columnas.
El escalado se hace dentro del pipeline de sklearn (para no filtrar información del test).
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src import config
from src.quality import profile


def features_cardio(df: DataFrame) -> DataFrame:
    return (
        df.withColumn("gender_m", (F.col("gender") == "m").cast("int"))
        .withColumn("bmi", F.round(F.col("weight") / F.pow(F.col("height") / 100.0, 2), 2))
        .withColumn("pulse_pressure", F.col("ap_hi") - F.col("ap_lo"))
        .select("age", "gender_m", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure",
                "cholesterol", "gluc", "smoke", "alco", "active", "target")
    )


def features_uci(df: DataFrame) -> DataFrame:
    for col, levels in config.UCI_ONE_HOT.items():
        if col not in df.columns:
            continue
        for level in levels[1:]:  # el primer nivel queda como referencia
            df = df.withColumn(f"{col}_{level}", (F.col(col) == level).cast("int"))
        df = df.drop(col)
    data_cols = [c for c in df.columns if not c.startswith("_") and c != "target"]
    return df.select(*data_cols, "target")


def build_features(spark: SparkSession, name: str) -> dict:
    df = spark.read.parquet(str(config.SILVER / name))
    df = features_cardio(df) if name == "cardio" else features_uci(df)
    df.coalesce(1).write.mode("overwrite").parquet(str(config.GOLD / name))
    out = spark.read.parquet(str(config.GOLD / name))
    return profile(out, name, "gold", {"features": [c for c in out.columns if c != "target"]})
