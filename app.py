"""
Dry Bean Classifier — Streamlit demo app.

Upload a test CSV, pick one of five trained classifiers, and inspect the
evaluation metrics, a confusion matrix and the full classification report.

The five estimators, the feature scaler and the label encoder are trained
offline by ``model/train_models.py`` and loaded here from the ``model/``
directory.
"""

from __future__ import annotations

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
DEFAULT_TEST_CSV = os.path.join(HERE, "test_data.csv")
METRIC_KEYS = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]

st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🫘",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load scaler, encoder, metadata and every fitted model once."""
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
    meta = joblib.load(os.path.join(MODEL_DIR, "metadata.joblib"))
    models = {
        name: joblib.load(os.path.join(MODEL_DIR, fname))
        for name, fname in meta["file_names"].items()
    }
    return scaler, encoder, meta, models


@st.cache_data(show_spinner=False)
def load_training_metrics():
    path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


# --------------------------------------------------------------------------- #
# Load everything up front
# --------------------------------------------------------------------------- #
try:
    scaler, encoder, meta, models = load_artifacts()
except FileNotFoundError:
    st.error(
        "Trained model files were not found. Run `python model/train_models.py` "
        "before launching the app."
    )
    st.stop()

feature_names = meta["feature_names"]
target_col = meta["target"]
class_labels = list(encoder.classes_)
training_metrics = load_training_metrics()


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🫘 Dry Bean Multiclass Classifier")
st.markdown(
    "Compare **five** classification models on the **UCI Dry Bean** dataset "
    "(16 morphological features, 7 bean varieties). Upload a test CSV, choose a "
    "model, and explore the evaluation metrics, confusion matrix and "
    "classification report."
)


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Controls")

    model_name = st.selectbox("Choose a model", list(models.keys()))

    st.markdown("---")
    st.subheader("Test data")
    uploaded = st.file_uploader("Upload a test CSV", type=["csv"])
    use_default = st.checkbox(
        "Use bundled test_data.csv", value=uploaded is None,
        help="Falls back to the hold-out split shipped with the repo.",
    )

    st.markdown("---")
    with st.expander("Expected CSV format"):
        st.write(
            "The file must contain the 16 feature columns below. A `Class` "
            "column (true label) is optional — include it to see metrics."
        )
        st.code(", ".join(feature_names), language="text")
        st.write("**Classes:** " + ", ".join(class_labels))


# --------------------------------------------------------------------------- #
# Resolve the data source
# --------------------------------------------------------------------------- #
data = None
source_label = ""
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        source_label = f"Uploaded file: `{uploaded.name}`"
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()
elif use_default and os.path.exists(DEFAULT_TEST_CSV):
    data = pd.read_csv(DEFAULT_TEST_CSV)
    source_label = "Bundled `test_data.csv`"

if data is None:
    st.info("⬅️ Upload a test CSV or tick **Use bundled test_data.csv** to begin.")
    st.stop()

# Validate feature columns.
missing = [c for c in feature_names if c not in data.columns]
if missing:
    st.error(
        "The uploaded data is missing required feature columns: "
        + ", ".join(missing)
    )
    st.stop()

st.caption(source_label + f" — {len(data):,} rows.")

has_labels = target_col in data.columns
X = data[feature_names].values
X_scaled = scaler.transform(X)

model = models[model_name]
pred_idx = model.predict(X_scaled)
proba = model.predict_proba(X_scaled)
pred_labels = encoder.inverse_transform(pred_idx)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_pred, tab_metrics, tab_compare, tab_data = st.tabs(
    ["🔮 Predictions", "📊 Metrics & Report", "🏆 Model Comparison", "🗂️ Data preview"]
)

with tab_pred:
    st.subheader(f"Predictions — {model_name}")
    out = data.copy()
    out["Predicted_Class"] = pred_labels
    out["Confidence"] = proba.max(axis=1).round(4)
    st.dataframe(out.head(200), use_container_width=True)
    st.download_button(
        "⬇️ Download predictions (CSV)",
        out.to_csv(index=False).encode(),
        file_name=f"predictions_{model_name.replace(' ', '_').lower()}.csv",
        mime="text/csv",
    )

    st.markdown("**Predicted class distribution**")
    dist = pd.Series(pred_labels).value_counts().reindex(class_labels, fill_value=0)
    st.bar_chart(dist)


with tab_metrics:
    if not has_labels:
        st.warning(
            f"No `{target_col}` column found in the data, so metrics cannot be "
            "computed. Predictions are still available in the other tabs."
        )
    else:
        y_true = encoder.transform(data[target_col].values)
        m = compute_metrics(y_true, pred_idx, proba)

        st.subheader(f"Evaluation metrics — {model_name}")
        cols = st.columns(6)
        for col, key in zip(cols, METRIC_KEYS):
            col.metric(key, f"{m[key]:.4f}")

        st.markdown("---")
        left, right = st.columns([1, 1])

        with left:
            st.markdown("#### Confusion matrix")
            cm = confusion_matrix(y_true, pred_idx)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="YlGnBu",
                xticklabels=class_labels, yticklabels=class_labels, ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix — {model_name}")
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
            fig.tight_layout()
            st.pyplot(fig)

        with right:
            st.markdown("#### Classification report")
            report = classification_report(
                y_true, pred_idx, target_names=class_labels,
                output_dict=True, zero_division=0,
            )
            st.dataframe(
                pd.DataFrame(report).transpose().round(3),
                use_container_width=True,
            )


with tab_compare:
    st.subheader("All models on the current test data")
    if not has_labels:
        st.warning(
            f"Upload data that includes the `{target_col}` column to compare "
            "models on your own test set."
        )
    else:
        y_true = encoder.transform(data[target_col].values)
        rows = {}
        for name, mdl in models.items():
            p_idx = mdl.predict(X_scaled)
            p_proba = mdl.predict_proba(X_scaled)
            rows[name] = compute_metrics(y_true, p_idx, p_proba)
        table = pd.DataFrame(rows).T[METRIC_KEYS]

        st.dataframe(
            table.style.format("{:.4f}").highlight_max(axis=0, color="#b6e2b6"),
            use_container_width=True,
        )
        best = table["Accuracy"].idxmax()
        st.success(f"🏆 Best accuracy on this test set: **{best}** "
                   f"({table.loc[best, 'Accuracy']:.4f})")

        st.markdown("#### Accuracy comparison")
        st.bar_chart(table["Accuracy"])

    if training_metrics:
        with st.expander("Reference metrics from training (hold-out split)"):
            st.dataframe(
                pd.DataFrame(training_metrics).T[METRIC_KEYS].style.format("{:.4f}"),
                use_container_width=True,
            )


with tab_data:
    st.subheader("Uploaded data preview")
    st.dataframe(data.head(200), use_container_width=True)
    st.markdown("**Summary statistics**")
    st.dataframe(data[feature_names].describe().T.round(3), use_container_width=True)


st.markdown("---")
st.caption(
    "M.Tech (AIML/DSE) — Machine Learning Assignment 2 · UCI Dry Bean dataset · "
    "Logistic Regression · Decision Tree · kNN · Naive Bayes · Random Forest."
)
