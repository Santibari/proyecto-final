"""Etapa 4 - Modelado.

Para cada dataset: partición 80/20 estratificada, búsqueda aleatoria de
hiperparámetros con validación cruzada estratificada de 5 folds (métrica AUC-ROC)
y evaluación en el conjunto de prueba. Todo queda registrado en MLflow.
"""
import json
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config

MODEL_LABELS = {
    "logreg": "Regresión logística",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "Red neuronal (MLP)",
}


def model_space() -> dict:
    """Modelos y espacios de búsqueda. Los modelos sensibles a la escala llevan StandardScaler."""
    s = config.SEED
    return {
        "logreg": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=s))]),
            {"clf__C": loguniform(1e-3, 1e2)},
        ),
        "random_forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=s, n_jobs=1))]),
            {"clf__n_estimators": randint(150, 400), "clf__max_depth": randint(3, 14),
             "clf__min_samples_leaf": randint(1, 20), "clf__max_features": ["sqrt", 0.5]},
        ),
        "xgboost": (
            Pipeline([("clf", XGBClassifier(random_state=s, n_jobs=1, eval_metric="logloss",
                                            tree_method="hist"))]),
            {"clf__n_estimators": randint(100, 400), "clf__max_depth": randint(2, 7),
             "clf__learning_rate": loguniform(0.01, 0.3), "clf__subsample": uniform(0.6, 0.4),
             "clf__colsample_bytree": uniform(0.6, 0.4)},
        ),
        "mlp": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", MLPClassifier(max_iter=500, early_stopping=True, random_state=s))]),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32)],
             "clf__alpha": loguniform(1e-5, 1e-1), "clf__learning_rate_init": loguniform(1e-4, 1e-2)},
        ),
    }


def load_gold(name: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(config.GOLD / name)
    return df.drop(columns="target"), df["target"].astype(int)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def tune(estimator, params, X, y) -> RandomizedSearchCV:
    search = RandomizedSearchCV(
        estimator, params, n_iter=config.N_ITER_SEARCH, scoring="roc_auc",
        cv=StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED),
        random_state=config.SEED, n_jobs=-1, refit=True,
    )
    return search.fit(X, y)


def train_dataset(name: str, logger=print) -> pd.DataFrame:
    X, y = load_gold(name)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    joblib.dump((X_tr, X_te, y_tr, y_te), config.MODELS / f"{name}_split.joblib")

    mlflow.set_experiment(f"heart-{name}")
    rows, rocs = [], []
    for key, (estimator, params) in model_space().items():
        t0 = time.time()
        search = tune(estimator, params, X_tr, y_tr)
        model = search.best_estimator_
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = compute_metrics(y_te, pred, proba)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        cv_std = search.cv_results_["std_test_score"][search.best_index_]
        elapsed = time.time() - t0

        with mlflow.start_run(run_name=key):
            mlflow.set_tags({"dataset": name, "model": MODEL_LABELS[key]})
            mlflow.log_params({k.replace("clf__", ""): v for k, v in search.best_params_.items()})
            mlflow.log_params({"n_train": len(X_tr), "n_test": len(X_te), "n_features": X.shape[1]})
            mlflow.log_metrics({**{f"test_{k}": v for k, v in m.items()},
                                "cv_roc_auc_mean": search.best_score_, "cv_roc_auc_std": cv_std,
                                "train_seconds": elapsed})
            mlflow.sklearn.log_model(model, artifact_path="model")

        joblib.dump(model, config.MODELS / f"{name}_{key}.joblib")
        fpr, tpr, _ = roc_curve(y_te, proba)
        rocs.append(pd.DataFrame({"dataset": name, "model": key, "fpr": fpr, "tpr": tpr}))
        rows.append({"dataset": name, "model": key, "model_label": MODEL_LABELS[key], **m,
                     "cv_roc_auc_mean": search.best_score_, "cv_roc_auc_std": cv_std,
                     "tn": tn, "fp": fp, "fn": fn, "tp": tp, "train_seconds": round(elapsed, 1),
                     "best_params": json.dumps({k.replace("clf__", ""): (v if not isinstance(v, np.generic) else v.item())
                                                for k, v in search.best_params_.items()}, default=str)})
        logger(f"[{name}] {key}: AUC={m['roc_auc']:.3f} recall={m['recall']:.3f} ({elapsed:.0f}s)")

    pd.concat(rocs).to_csv(config.REPORTS / f"roc_{name}.csv", index=False)
    return pd.DataFrame(rows)


def train_all(logger=print) -> pd.DataFrame:
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    results = pd.concat([train_dataset(n, logger) for n in config.DATASETS], ignore_index=True)
    results.to_csv(config.REPORTS / "metrics.csv", index=False)
    return results
