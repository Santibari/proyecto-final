"""Esquemas explícitos (tipados) de los datos crudos.

Definir el esquema en vez de inferirlo garantiza que cada variable se represente
según su naturaleza: continuas como double, conteos/ordinales como integer y
categóricas nominales como string o integer codificado.
"""
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

CARDIO_SCHEMA = StructType([
    StructField("age", DoubleType(), False),         # años (continua)
    StructField("gender", StringType(), False),      # nominal f/m
    StructField("height", IntegerType(), False),     # cm
    StructField("weight", DoubleType(), False),      # kg
    StructField("ap_hi", IntegerType(), False),      # presión sistólica
    StructField("ap_lo", IntegerType(), False),      # presión diastólica
    StructField("cholesterol", IntegerType(), False),  # ordinal 1-3
    StructField("gluc", IntegerType(), False),       # ordinal 1-3
    StructField("smoke", IntegerType(), False),      # binaria
    StructField("alco", IntegerType(), False),       # binaria
    StructField("active", IntegerType(), False),     # binaria
    StructField("target", IntegerType(), False),     # binaria (variable dependiente)
])

UCI_SCHEMA = StructType([
    StructField("age", IntegerType(), True),
    StructField("sex", IntegerType(), True),       # binaria
    StructField("cp", IntegerType(), True),        # nominal 1-4 (tipo de dolor de pecho)
    StructField("trestbps", IntegerType(), True),  # presión en reposo
    StructField("chol", IntegerType(), True),      # colesterol sérico
    StructField("fbs", IntegerType(), True),       # binaria
    StructField("restecg", IntegerType(), True),   # nominal 0-2
    StructField("thalach", IntegerType(), True),   # frecuencia cardiaca máxima
    StructField("exang", IntegerType(), True),     # binaria
    StructField("oldpeak", DoubleType(), True),    # continua
    StructField("slope", IntegerType(), True),     # nominal 1-3
    StructField("ca", IntegerType(), True),        # conteo 0-3
    StructField("thal", IntegerType(), True),      # nominal 3/6/7
    StructField("target", IntegerType(), True),    # 0-4 -> se binariza en silver
])

SCHEMAS = {"cardio": CARDIO_SCHEMA, "cleveland": UCI_SCHEMA, "hungarian": UCI_SCHEMA}
