"""Dashboard de resultados y observabilidad del pipeline (Streamlit)."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title="Enfermedad cardiovascular - Big Data", layout="wide")

# Paleta categórica fija (orden validado para daltonismo); el color sigue a la entidad
MODEL_COLORS = {
    "Regresión logística": "#2a78d6",
    "Random Forest": "#eb6834",
    "XGBoost": "#1baf7a",
    "Red neuronal (MLP)": "#eda100",
}
TARGET_COLORS = {"Sin enfermedad": "#2a78d6", "Con enfermedad": "#eb6834"}
SINGLE = "#2a78d6"
LAYOUT = dict(font=dict(size=13), plot_bgcolor="#fcfcfb", paper_bgcolor="rgba(0,0,0,0)",
              margin=dict(t=50, l=10, r=10, b=10), legend_title_text="")
R = config.REPORTS


def fig_style(fig):
    fig.update_layout(**LAYOUT)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e6e5e1")
    return fig


@st.cache_data(ttl=30)
def load_csv(name):
    p = R / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(ttl=30)
def load_quality():
    rows = []
    for f in sorted((R / "quality").glob("*.json")):
        rows.append(json.loads(f.read_text(encoding="utf-8")))
    return rows


st.title("Predicción de enfermedad cardiovascular")
st.caption("Pipeline de Big Data: PySpark (bronze → silver → gold) · Prefect · MLflow · Streamlit")

metrics = load_csv("metrics.csv")
if metrics is None:
    st.info("El pipeline todavía se está ejecutando o no ha corrido. "
            "Revisa su avance en Prefect: http://localhost:4200 — esta página se actualiza al recargar.")

tabs = st.tabs(["Pipeline", "Calidad de datos", "Exploración (EDA)", "Modelos",
                "Interpretabilidad (SHAP)", "Generalización"])

# ---------------------------------------------------------------- Pipeline
with tabs[0]:
    runs_file = R / "pipeline_runs.json"
    if runs_file.exists():
        runs = json.loads(runs_file.read_text(encoding="utf-8"))
        last = runs[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Ejecuciones registradas", len(runs))
        c2.metric("Duración de la última ejecución", f"{last['total_seconds']:.0f} s")
        c3.metric("Etapas completadas", sum(s["status"] == "ok" for s in last["stages"]))
        stages = pd.DataFrame(last["stages"])
        stages["etapa"] = stages["stage"] + stages["dataset"].fillna("").map(lambda d: f" · {d}" if d else "")
        fig = px.bar(stages, x="seconds", y="etapa", orientation="h",
                     title="Duración por etapa (última ejecución, segundos)",
                     color_discrete_sequence=[SINGLE])
        fig.update_yaxes(autorange="reversed", title="")
        st.plotly_chart(fig_style(fig), use_container_width=True)
        st.caption(f"Inicio: {last['started_at']} (UTC). Logs detallados en Prefect (http://localhost:4200) "
                   "y experimentos en MLflow (http://localhost:5000).")
    q = load_quality()
    if q:
        counts = pd.DataFrame([{"dataset": x["dataset"], "capa": x["layer"], "filas": x["rows"]} for x in q])
        counts["capa"] = pd.Categorical(counts["capa"], ["bronze", "silver", "gold"], ordered=True)
        st.subheader("Filas por capa del data lake")
        st.dataframe(counts.pivot(index="dataset", columns="capa", values="filas"), use_container_width=True)

# ---------------------------------------------------------------- Calidad
with tabs[1]:
    q = load_quality()
    if not q:
        st.warning("Sin reportes de calidad todavía.")
    else:
        ds = st.selectbox("Dataset", list(config.DATASETS), key="q_ds")
        by_layer = {x["layer"]: x for x in q if x["dataset"] == ds}
        if "silver" in by_layer:
            log = by_layer["silver"]["limpieza"]
            c1, c2 = st.columns(2)
            with c1:
                rem = pd.DataFrame(list(log["filas_eliminadas"].items()), columns=["regla", "filas"])
                fig = px.bar(rem, x="filas", y="regla", orientation="h", text="filas",
                             title="Filas eliminadas por regla de limpieza", color_discrete_sequence=[SINGLE])
                fig.update_yaxes(title="")
                st.plotly_chart(fig_style(fig), use_container_width=True)
            with c2:
                if "bronze" in by_layer:
                    nb = pd.Series(by_layer["bronze"]["nulls"])
                    nb = nb[nb > 0].sort_values()
                    if len(nb):
                        fig = px.bar(x=nb.values, y=nb.index, orientation="h", text=nb.values,
                                     title="Valores faltantes en bronze (antes de limpiar)",
                                     color_discrete_sequence=[SINGLE])
                        fig.update_layout(xaxis_title="nulos", yaxis_title="")
                        st.plotly_chart(fig_style(fig), use_container_width=True)
                    else:
                        st.success("Sin valores faltantes en bronze.")
            st.markdown(f"**Columnas descartadas (>{config.MAX_NULL_FRACTION:.0%} nulos):** "
                        f"{', '.join(log['columnas_descartadas']) or 'ninguna'}")
            if log["imputacion"]:
                st.markdown("**Imputación:**")
                st.dataframe(pd.DataFrame(log["imputacion"]).T, use_container_width=True)
        rows = {k: v["rows"] for k, v in by_layer.items()}
        st.markdown(f"**Filas:** bronze {rows.get('bronze', '-')} → silver {rows.get('silver', '-')} "
                    f"→ gold {rows.get('gold', '-')}")

# ---------------------------------------------------------------- EDA
with tabs[2]:
    ds = st.selectbox("Dataset", list(config.DATASETS), key="eda_ds")
    gold = config.GOLD / ds
    if not gold.exists():
        st.warning("La capa gold aún no existe.")
    else:
        df = pd.read_parquet(gold)
        df["Diagnóstico"] = df["target"].map({0: "Sin enfermedad", 1: "Con enfermedad"})
        c1, c2 = st.columns([1, 2])
        with c1:
            bal = df["Diagnóstico"].value_counts().reset_index()
            fig = px.bar(bal, x="Diagnóstico", y="count", color="Diagnóstico", text="count",
                         color_discrete_map=TARGET_COLORS, title="Balance de clases")
            fig.update_layout(showlegend=False, yaxis_title="pacientes", xaxis_title="")
            st.plotly_chart(fig_style(fig), use_container_width=True)
        with c2:
            corr = df.drop(columns="Diagnóstico").corr(numeric_only=True)["target"].drop("target").sort_values()
            fig = px.bar(x=corr.values, y=corr.index, orientation="h",
                         color=corr.values > 0, color_discrete_map={True: "#e34948", False: "#2a78d6"},
                         title="Correlación de cada variable con el diagnóstico")
            fig.update_layout(showlegend=False, xaxis_title="correlación de Pearson", yaxis_title="")
            st.plotly_chart(fig_style(fig), use_container_width=True)
        var = st.selectbox("Variable", [c for c in df.columns if c not in ("target", "Diagnóstico")])
        fig = px.histogram(df, x=var, color="Diagnóstico", barmode="overlay", opacity=0.65,
                           color_discrete_map=TARGET_COLORS, title=f"Distribución de {var} por diagnóstico")
        st.plotly_chart(fig_style(fig), use_container_width=True)

# ---------------------------------------------------------------- Modelos
with tabs[3]:
    if metrics is not None:
        ds = st.selectbox("Dataset", list(config.DATASETS), key="m_ds")
        m = metrics[metrics["dataset"] == ds]
        best = m.loc[m["roc_auc"].idxmax()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mejor modelo (AUC)", best["model_label"])
        c2.metric("AUC-ROC", f"{best['roc_auc']:.3f}")
        c3.metric("Recall", f"{best['recall']:.3f}")
        c4.metric("F1", f"{best['f1']:.3f}")
        long = m.melt(id_vars="model_label", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
                      var_name="métrica", value_name="valor")
        fig = px.bar(long, x="métrica", y="valor", color="model_label", barmode="group",
                     color_discrete_map=MODEL_COLORS, title=f"Métricas en el conjunto de prueba - {ds}",
                     hover_data={"valor": ":.3f"})
        fig.update_yaxes(range=[0.4, 1], title="")
        fig.update_layout(bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(fig_style(fig), use_container_width=True)

        roc = load_csv(f"roc_{ds}.csv")
        if roc is not None:
            fig = go.Figure()
            labels = dict(zip(m["model"], m["model_label"]))
            for key, d in roc.groupby("model", sort=False):
                lab = labels[key]
                auc = m.loc[m["model"] == key, "roc_auc"].iloc[0]
                fig.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", line=dict(width=2, color=MODEL_COLORS[lab]),
                                         name=f"{lab} (AUC {auc:.3f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                                     line=dict(dash="dash", color="#a3a29c", width=1)))
            fig.update_layout(title="Curvas ROC", xaxis_title="Tasa de falsos positivos",
                              yaxis_title="Tasa de verdaderos positivos", hovermode="closest")
            st.plotly_chart(fig_style(fig), use_container_width=True)

        st.subheader("Tabla de resultados")
        show = m[["model_label", "accuracy", "precision", "recall", "f1", "roc_auc", "cv_roc_auc_mean",
                  "cv_roc_auc_std", "tp", "fn", "fp", "tn", "train_seconds", "best_params"]]
        st.dataframe(show.style.format(precision=3), use_container_width=True, hide_index=True)
        st.caption("tp/fn/fp/tn: matriz de confusión en prueba (umbral 0,5). cv_*: validación cruzada de 5 folds "
                   "en entrenamiento. El recall es prioritario: un falso negativo es un enfermo no detectado.")

# ---------------------------------------------------------------- SHAP
with tabs[4]:
    ds = st.selectbox("Dataset", list(config.DATASETS), key="s_ds")
    shap_df = load_csv(f"shap_{ds}.csv")
    if shap_df is None:
        st.warning("SHAP aún no calculado.")
    else:
        label = metrics.set_index("model").loc[shap_df["model"].iloc[0], "model_label"]
        label = label.iloc[0] if isinstance(label, pd.Series) else label
        top = shap_df.head(15).iloc[::-1]
        fig = px.bar(top, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[SINGLE],
                     title=f"Importancia de variables (media |SHAP|) - {ds}, {label}")
        fig.update_layout(xaxis_title="impacto medio en la predicción", yaxis_title="")
        st.plotly_chart(fig_style(fig), use_container_width=True)
        img = config.FIGURES / f"shap_{ds}.png"
        if img.exists():
            with st.expander("Ver gráfico SHAP de dispersión (beeswarm)"):
                st.image(str(img))

# ---------------------------------------------------------------- Generalización
with tabs[5]:
    gen = load_csv("generalization.csv")
    if gen is None or metrics is None:
        st.warning("Experimento de generalización aún no ejecutado.")
    else:
        st.markdown("¿Un modelo entrenado con pacientes de **Cleveland (EE. UU.)** funciona con pacientes de "
                    "**Hungría**? Se usan solo las variables que ambos datasets comparten.")
        hung = metrics[metrics["dataset"] == "hungarian"].set_index("model")["roc_auc"]
        g = gen.assign(hungarian_interno=gen["model"].map(hung))
        long = g.melt(id_vars="model_label", value_vars=["cleveland_cv_roc_auc", "hungarian_roc_auc", "hungarian_interno"],
                      var_name="escenario", value_name="AUC")
        long["escenario"] = long["escenario"].map({
            "cleveland_cv_roc_auc": "Cleveland (validación cruzada)",
            "hungarian_roc_auc": "Entrenado en Cleveland → probado en Hungarian",
            "hungarian_interno": "Entrenado y probado en Hungarian"})
        fig = px.bar(long, x="model_label", y="AUC", color="escenario", barmode="group",
                     color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a"], hover_data={"AUC": ":.3f"},
                     title="AUC-ROC por escenario")
        fig.update_yaxes(range=[0.5, 1])
        fig.update_layout(xaxis_title="", bargap=0.25, bargroupgap=0.08, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_style(fig), use_container_width=True)
        cols = ["model_label", "cleveland_cv_roc_auc"] + [c for c in gen.columns if c.startswith("hungarian_")]
        st.dataframe(gen[cols].style.format(precision=3), use_container_width=True, hide_index=True)
