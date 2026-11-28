"""Configuración central del pipeline: rutas, reglas de limpieza y parámetros."""
import os
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
MODELS = DATA / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

DATASETS = {
    "cardio": "Cardio_Data.csv",
    "cleveland": "Cleveland_Data.csv",
    "hungarian": "Hungarian_Data.csv",
}
UCI = ("cleveland", "hungarian")

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_SEARCH = int(os.getenv("N_ITER_SEARCH", "6"))

# Rangos fisiológicos para Cardio (valores fuera de rango se consideran errores de captura)
CARDIO_RANGES = {
    "ap_hi": (70, 250),    # presión sistólica mmHg
    "ap_lo": (40, 200),    # presión diastólica mmHg
    "height": (120, 220),  # cm
    "weight": (30, 200),   # kg
}

# Código de faltante en los datasets UCI
UCI_MISSING_CODE = -9
# Rangos válidos de variables categóricas UCI (otros valores -> nulo)
UCI_VALID_CATEGORIES = {
    "cp": [1, 2, 3, 4],
    "restecg": [0, 1, 2],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
    "fbs": [0, 1],
    "exang": [0, 1],
    "sex": [0, 1],
}
# Columnas con más de esta fracción de nulos se descartan
MAX_NULL_FRACTION = 0.5

# Variables categóricas nominales que se codifican one-hot (nivel base = primero)
UCI_ONE_HOT = {
    "cp": [1, 2, 3, 4],
    "restecg": [0, 1, 2],
    "slope": [1, 2, 3],
    "thal": [3, 6, 7],
}

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:{(ROOT / 'mlruns').as_posix()}")

for p in (BRONZE, SILVER, GOLD, MODELS, REPORTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
