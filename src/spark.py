"""Creación de la sesión de Spark (modo local, usa todos los núcleos del contenedor)."""
import os

from pyspark.sql import SparkSession


def get_spark() -> SparkSession:
    spark = (
        SparkSession.builder.appName("heart-disease-pipeline")
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
