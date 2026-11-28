# Imagen única para el pipeline (PySpark + ML) y el dashboard (Streamlit)
FROM python:3.11-slim-bookworm

# Spark necesita Java; procps provee `ps`, que usan los scripts de Spark
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PROJECT_ROOT=/app \
    PYSPARK_PYTHON=python

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY dashboard ./dashboard
COPY data/raw ./data/raw

CMD ["python", "-m", "src.flow"]
