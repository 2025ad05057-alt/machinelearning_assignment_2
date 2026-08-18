"""
Dry Bean Classifier - Streamlit demo app.

Upload a test CSV, pick one of five trained classifiers, and inspect the
evaluation metrics, a confusion matrix and the full classification report.

The five estimators, the feature scaler and the label encoder are trained
offline by model/train_models.py and loaded here from the model/ directory.
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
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


@st.cache_resource(show_spinner=False)
def load_artifacts(model_dir):
    """Load scaler, encoder, metadata and every fitted model once."""
    scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    encoder = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    meta = joblib.load(os.path.join(model_dir, "metadata.joblib"))
    models = {
        name: joblib.load(os.path.join(model_dir, fname))
        for name, fname in meta["file_names"].items()
    }
    return scaler, encoder, meta, models


@st.cache_data(show_spinner=False)
def load_training_metrics(model_dir):
    """Load the metrics computed during training, if present."""
    path = os.path.join(model_dir, "metrics.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


def compute_metrics(y_true, y_pred, y_proba):
    """Return the six required metrics for a multiclass problem."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


class DryBeanApp:
    """Renders the whole Streamlit interface for the Dry Bean classifier."""

    def __init__(self):
        self.scaler, self.encoder, self.meta, self.models = load_artifacts(MODEL_DIR)
        self.feature_names = self.meta["feature_names"]
        self.target_col = self.meta["target"]
        self.class_labels = list(self.encoder.classes_)
        self.training_metrics = load_training_metrics(MODEL_DIR)

        # Runtime state, filled in during run().
        self.data = None
        self.source_label = ""
        self.model_name = None
        self.X_scaled = None
        self.pred_idx = None
        self.proba = None
        self.pred_labels = None

    def render_header(self):
        st.title("Dry Bean Multiclass Classifier")
        st.markdown(
            "Compare five classification models on the UCI Dry Bean dataset "
            "(16 morphological features, 7 bean varieties). Upload a test CSV, "
            "choose a model, and explore the evaluation metrics, confusion "
            "matrix and classification report."
        )

    def render_sidebar(self):
        """Draw sidebar controls and return the chosen model and data source."""
        with st.sidebar:
            st.header("Controls")
            self.model_name = st.selectbox("Choose a model", list(self.models.keys()))

            st.markdown("---")
            st.subheader("Test data")
            uploaded = st.file_uploader("Upload a test CSV", type=["csv"])
            use_default = st.checkbox(
                "Use bundled test_data.csv",
                value=uploaded is None,
                help="Falls back to the hold-out split shipped with the repo.",
            )

            st.markdown("---")
            with st.expander("Expected CSV format"):
                st.write(
                    "The file must contain the 16 feature columns below. A "
                    "Class column (true label) is optional; include it to see "
                    "metrics."
                )
                st.code(", ".join(self.feature_names), language="text")
                st.write("Classes: " + ", ".join(self.class_labels))
        return uploaded, use_default

    def resolve_data(self, uploaded, use_default):
        """Load data from the upload or the bundled CSV, then validate it."""
        if uploaded is not None:
            try:
                self.data = pd.read_csv(uploaded)
                self.source_label = f"Uploaded file: {uploaded.name}"
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV: {exc}")
                st.stop()
        elif use_default and os.path.exists(DEFAULT_TEST_CSV):
            self.data = pd.read_csv(DEFAULT_TEST_CSV)
            self.source_label = "Bundled test_data.csv"

        if self.data is None:
            st.info("Upload a test CSV or tick 'Use bundled test_data.csv' to begin.")
            st.stop()

        missing = [c for c in self.feature_names if c not in self.data.columns]
        if missing:
            st.error(
                "The uploaded data is missing required feature columns: "
                + ", ".join(missing)
            )
            st.stop()

        st.caption(f"{self.source_label} - {len(self.data):,} rows.")

    def prepare_predictions(self):
        """Scale the features and run the selected model."""
        self.X_scaled = self.scaler.transform(self.data[self.feature_names].values)
        model = self.models[self.model_name]
        self.pred_idx = model.predict(self.X_scaled)
        self.proba = model.predict_proba(self.X_scaled)
        self.pred_labels = self.encoder.inverse_transform(self.pred_idx)

    def has_labels(self):
        return self.target_col in self.data.columns

    def true_labels(self):
        return self.encoder.transform(self.data[self.target_col].values)

    def render_predictions_tab(self):
        st.subheader(f"Predictions - {self.model_name}")
        out = self.data.copy()
        out["Predicted_Class"] = self.pred_labels
        out["Confidence"] = self.proba.max(axis=1).round(4)
        st.dataframe(out.head(200), use_container_width=True)
        st.download_button(
            "Download predictions (CSV)",
            out.to_csv(index=False).encode(),
            file_name=f"predictions_{self.model_name.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )
        st.markdown("**Predicted class distribution**")
        dist = pd.Series(self.pred_labels).value_counts().reindex(
            self.class_labels, fill_value=0
        )
        st.bar_chart(dist)

    def render_metrics_tab(self):
        if not self.has_labels():
            st.warning(
                f"No {self.target_col} column found in the data, so metrics "
                "cannot be computed. Predictions are still available in the "
                "other tabs."
            )
            return

        y_true = self.true_labels()
        m = compute_metrics(y_true, self.pred_idx, self.proba)

        st.subheader(f"Evaluation metrics - {self.model_name}")
        cols = st.columns(6)
        for col, key in zip(cols, METRIC_KEYS):
            col.metric(key, f"{m[key]:.4f}")

        st.markdown("---")
        left, right = st.columns([1, 1])

        with left:
            st.markdown("#### Confusion matrix")
            cm = confusion_matrix(y_true, self.pred_idx)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="YlGnBu",
                xticklabels=self.class_labels, yticklabels=self.class_labels, ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix - {self.model_name}")
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
            fig.tight_layout()
            st.pyplot(fig)

        with right:
            st.markdown("#### Classification report")
            report = classification_report(
                y_true, self.pred_idx, target_names=self.class_labels,
                output_dict=True, zero_division=0,
            )
            st.dataframe(
                pd.DataFrame(report).transpose().round(3),
                use_container_width=True,
            )

    def render_comparison_tab(self):
        st.subheader("All models on the current test data")
        if not self.has_labels():
            st.warning(
                f"Upload data that includes the {self.target_col} column to "
                "compare models on your own test set."
            )
        else:
            y_true = self.true_labels()
            rows = {}
            for name, model in self.models.items():
                p_idx = model.predict(self.X_scaled)
                p_proba = model.predict_proba(self.X_scaled)
                rows[name] = compute_metrics(y_true, p_idx, p_proba)
            table = pd.DataFrame(rows).T[METRIC_KEYS]

            st.dataframe(
                table.style.format("{:.4f}").highlight_max(axis=0, color="#b6e2b6"),
                use_container_width=True,
            )
            best = table["Accuracy"].idxmax()
            st.success(
                f"Best accuracy on this test set: {best} "
                f"({table.loc[best, 'Accuracy']:.4f})"
            )
            st.markdown("#### Accuracy comparison")
            st.bar_chart(table["Accuracy"])

        if self.training_metrics:
            with st.expander("Reference metrics from training (hold-out split)"):
                st.dataframe(
                    pd.DataFrame(self.training_metrics).T[METRIC_KEYS].style.format("{:.4f}"),
                    use_container_width=True,
                )

    def render_data_tab(self):
        st.subheader("Uploaded data preview")
        st.dataframe(self.data.head(200), use_container_width=True)
        st.markdown("**Summary statistics**")
        st.dataframe(
            self.data[self.feature_names].describe().T.round(3),
            use_container_width=True,
        )

    def render_footer(self):
        st.markdown("---")
        st.caption(
            "M.Tech (AIML/DSE) - Machine Learning Assignment 2 - UCI Dry Bean "
            "dataset - Logistic Regression, Decision Tree, kNN, Naive Bayes, "
            "Random Forest."
        )

    def run(self):
        """Draw the full page from top to bottom."""
        self.render_header()
        uploaded, use_default = self.render_sidebar()
        self.resolve_data(uploaded, use_default)
        self.prepare_predictions()

        tab_pred, tab_metrics, tab_compare, tab_data = st.tabs(
            ["Predictions", "Metrics and Report", "Model Comparison", "Data preview"]
        )
        with tab_pred:
            self.render_predictions_tab()
        with tab_metrics:
            self.render_metrics_tab()
        with tab_compare:
            self.render_comparison_tab()
        with tab_data:
            self.render_data_tab()

        self.render_footer()


def main():
    st.set_page_config(page_title="Dry Bean Classifier", layout="wide")
    try:
        app = DryBeanApp()
    except FileNotFoundError:
        st.error(
            "Trained model files were not found. Run "
            "'python model/train_models.py' before launching the app."
        )
        st.stop()
    app.run()


if __name__ == "__main__":
    main()
