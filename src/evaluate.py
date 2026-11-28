"""Etapa 5 - Evaluación.

- Selección del mejor modelo por dataset (mayor AUC-ROC en prueba).
- Interpretabilidad con SHAP del mejor modelo.
- Experimento de generalización: entrenar en Cleveland y evaluar en Hungarian
  usando solo las variables comunes.
- Figuras para el informe.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402

from src import config  # noqa: E402
from src.train import MODEL_LABELS, compute_metrics, load_gold, model_space, tune  # noqa: E402

SHAP_SAMPLE = 500
# Paleta categórica fija (validada para daltonismo); el color sigue al modelo
MODEL_COLORS = dict(zip(MODEL_LABELS.values(), ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))


def best_models(metrics: pd.DataFrame) -> pd.DataFrame:
    best = metrics.loc[metrics.groupby("dataset")["roc_auc"].idxmax()]
    best.to_csv(config.REPORTS / "best_models.csv", index=False)
    return best


def shap_values(model, X_bg: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    clf = model.named_steps["clf"]
    if "scaler" not in model.named_steps:  # modelos de árboles (RF, XGBoost)
        vals = shap.TreeExplainer(clf)(X).values
        return vals[:, :, 1] if vals.ndim == 3 else vals
    Xs_bg = model.named_steps["scaler"].transform(X_bg)
    Xs = model.named_steps["scaler"].transform(X)
    if model.named_steps["clf"].__class__.__name__ == "LogisticRegression":
        return shap.LinearExplainer(clf, Xs_bg)(Xs).values
    f = lambda a: clf.predict_proba(a)[:, 1]  # noqa: E731  (MLP: explicador agnóstico)
    return shap.Explainer(f, shap.maskers.Independent(Xs_bg, max_samples=50))(Xs).values


def explain(name: str, model_key: str) -> pd.DataFrame:
    model = joblib.load(config.MODELS / f"{name}_{model_key}.joblib")
    X_tr, X_te, _, _ = joblib.load(config.MODELS / f"{name}_split.joblib")
    X = X_te.sample(min(SHAP_SAMPLE, len(X_te)), random_state=config.SEED)
    bg = X_tr.sample(min(200, len(X_tr)), random_state=config.SEED)
    vals = shap_values(model, bg, X)

    imp = (pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(vals).mean(axis=0)})
           .sort_values("mean_abs_shap", ascending=False))
    imp.insert(0, "model", model_key)
    imp.insert(0, "dataset", name)
    imp.to_csv(config.REPORTS / f"shap_{name}.csv", index=False)
    pd.DataFrame(vals, columns=X.columns).to_parquet(config.REPORTS / f"shap_values_{name}.parquet")
    X.reset_index(drop=True).to_parquet(config.REPORTS / f"shap_X_{name}.parquet")

    plt.figure()
    shap.summary_plot(vals, X, show=False, max_display=15)
    plt.title(f"SHAP - {name} ({MODEL_LABELS[model_key]})")
    plt.tight_layout()
    plt.savefig(config.FIGURES / f"shap_{name}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    return imp


def generalization(logger=print) -> pd.DataFrame:
    """Entrena con Cleveland y evalúa con Hungarian (variables comunes)."""
    Xc, yc = load_gold("cleveland")
    Xh, yh = load_gold("hungarian")
    common = [c for c in Xc.columns if c in Xh.columns]
    Xc, Xh = Xc[common], Xh[common]
    logger(f"Variables comunes Cleveland/Hungarian ({len(common)}): {common}")

    mlflow.set_experiment("heart-generalizacion")
    rows = []
    for key, (estimator, params) in model_space().items():
        search = tune(estimator, params, Xc, yc)
        proba = search.best_estimator_.predict_proba(Xh)[:, 1]
        m = compute_metrics(yh, (proba >= 0.5).astype(int), proba)
        with mlflow.start_run(run_name=f"{key}_cleveland_to_hungarian"):
            mlflow.set_tags({"train": "cleveland", "test": "hungarian", "model": MODEL_LABELS[key]})
            mlflow.log_param("features", ",".join(common))
            mlflow.log_metrics({"cleveland_cv_roc_auc": search.best_score_,
                                **{f"hungarian_{k}": v for k, v in m.items()}})
        rows.append({"model": key, "model_label": MODEL_LABELS[key],
                     "cleveland_cv_roc_auc": search.best_score_,
                     **{f"hungarian_{k}": v for k, v in m.items()}})
        logger(f"[generalización] {key}: AUC Cleveland(CV)={search.best_score_:.3f} "
               f"-> AUC Hungarian={m['roc_auc']:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(config.REPORTS / "generalization.csv", index=False)
    return out


def figures(metrics: pd.DataFrame, gen: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # Comparación de modelos
    long = metrics.melt(id_vars=["dataset", "model_label"],
                        value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
                        var_name="métrica", value_name="valor")
    g = sns.catplot(long, x="métrica", y="valor", hue="model_label", col="dataset", kind="bar",
                    palette=MODEL_COLORS, height=4, aspect=1.1)
    g.set(ylim=(0.4, 1.0))
    g.legend.set_title("Modelo")
    g.savefig(config.FIGURES / "model_comparison.png", dpi=150)
    plt.close("all")

    # Curvas ROC
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, name in zip(axes, config.DATASETS):
        roc = pd.read_csv(config.REPORTS / f"roc_{name}.csv")
        for key, d in roc.groupby("model"):
            auc = metrics.query("dataset == @name and model == @key")["roc_auc"].iloc[0]
            ax.plot(d["fpr"], d["tpr"], lw=2, color=MODEL_COLORS[MODEL_LABELS[key]], label=f"{MODEL_LABELS[key]} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(title=f"ROC - {name}", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "roc_curves.png", dpi=150)
    plt.close("all")

    # Generalización
    hung = metrics.query("dataset == 'hungarian'").set_index("model")["roc_auc"]
    comp = gen.assign(hungarian_interno=gen["model"].map(hung))
    comp = comp.melt(id_vars="model_label",
                     value_vars=["cleveland_cv_roc_auc", "hungarian_roc_auc", "hungarian_interno"],
                     var_name="escenario", value_name="AUC")
    comp["escenario"] = comp["escenario"].map({
        "cleveland_cv_roc_auc": "Cleveland (CV interna)",
        "hungarian_roc_auc": "Cleveland → Hungarian",
        "hungarian_interno": "Hungarian (entrenado en Hungarian)"})
    plt.figure(figsize=(9, 4.5))
    sns.barplot(comp, x="model_label", y="AUC", hue="escenario",
                palette=["#2a78d6", "#eb6834", "#1baf7a"])
    plt.ylim(0.5, 1.0)
    plt.xlabel("")
    plt.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    plt.title("Generalización entre poblaciones (AUC-ROC)")
    plt.tight_layout()
    plt.savefig(config.FIGURES / "generalization.png", dpi=150)
    plt.close("all")

    # EDA básico
    for name in config.DATASETS:
        df = pd.read_parquet(config.GOLD / name)
        corr = df.corr(numeric_only=True)["target"].drop("target").sort_values()
        plt.figure(figsize=(6, max(3, len(corr) * 0.3)))
        corr.plot.barh(color=np.where(corr > 0, "#c0392b", "#2e86c1"))
        plt.title(f"Correlación con el target - {name}")
        plt.tight_layout()
        plt.savefig(config.FIGURES / f"corr_target_{name}.png", dpi=150)
        plt.close("all")


def evaluate_all(logger=print) -> dict:
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    metrics = pd.read_csv(config.REPORTS / "metrics.csv")
    best = best_models(metrics)
    for _, r in best.iterrows():
        top = explain(r["dataset"], r["model"]).head(5)["feature"].tolist()
        logger(f"[{r['dataset']}] mejor modelo: {r['model_label']} (AUC={r['roc_auc']:.3f}); "
               f"top SHAP: {top}")
    gen = generalization(logger)
    figures(metrics, gen)
    return {"best": best[["dataset", "model", "roc_auc", "recall"]].to_dict("records"),
            "generalization": gen.to_dict("records")}
