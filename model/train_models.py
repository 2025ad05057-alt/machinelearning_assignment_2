"""
Train and persist five classification models on the UCI Dry Bean dataset.

Run from the project root:
    python model/train_models.py

Outputs (written to the model/ directory):
    scaler.joblib             StandardScaler fitted on the training split
    label_encoder.joblib      LabelEncoder for the 7 bean classes
    metadata.joblib           feature names, target name, class labels
    logistic_regression.joblib
    decision_tree.joblib
    knn.joblib
    naive_bayes.joblib
    random_forest.joblib
    metrics.json              evaluation metrics for every model

It also writes test_data.csv to the project root. That file is the hold-out
split which the Streamlit app consumes for evaluation.
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_CSV = os.path.join(ROOT, "dry_bean_dataset.csv")
TEST_CSV = os.path.join(ROOT, "test_data.csv")
TARGET = "Class"
RANDOM_STATE = 42
METRIC_KEYS = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]


def build_models():
    """Return the five classifiers to train, keyed by display name."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=1.0, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, random_state=RANDOM_STATE
        ),
        "kNN": KNeighborsClassifier(n_neighbors=11),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }


def file_name_for(model_name):
    """Return the joblib file name used to persist a given model."""
    return model_name.lower().replace(" ", "_") + ".joblib"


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


class DryBeanModelTrainer:
    """Load the dataset, train every model and save all artifacts."""

    def __init__(self, data_csv=DATA_CSV, out_dir=HERE, test_csv=TEST_CSV):
        self.data_csv = data_csv
        self.out_dir = out_dir
        self.test_csv = test_csv
        self.models = build_models()
        self.encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_names = []
        self.metrics = {}

    def load_data(self):
        """Read the CSV and split into feature matrix X and encoded labels y."""
        df = pd.read_csv(self.data_csv)
        self.feature_names = [c for c in df.columns if c != TARGET]
        X = df[self.feature_names].values
        y = self.encoder.fit_transform(df[TARGET].values)
        return X, y

    def split_and_scale(self, X, y):
        """Stratified 80/20 split, then standardise using train statistics."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
        self.scaler.fit(X_train)
        return (
            self.scaler.transform(X_train),
            self.scaler.transform(X_test),
            y_train,
            y_test,
            X_test,
        )

    def train(self, X_train, y_train, X_test, y_test):
        """Fit every model, record metrics and persist each estimator."""
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            self.metrics[name] = compute_metrics(y_test, y_pred, y_proba)
            joblib.dump(model, os.path.join(self.out_dir, file_name_for(name)))
            print(f"Trained {name:<20} accuracy={self.metrics[name]['Accuracy']:.4f}")

    def save_artifacts(self):
        """Persist scaler, encoder, metadata and metrics."""
        joblib.dump(self.scaler, os.path.join(self.out_dir, "scaler.joblib"))
        joblib.dump(self.encoder, os.path.join(self.out_dir, "label_encoder.joblib"))
        joblib.dump(
            {
                "feature_names": self.feature_names,
                "target": TARGET,
                "classes": list(self.encoder.classes_),
                "file_names": {n: file_name_for(n) for n in self.models},
            },
            os.path.join(self.out_dir, "metadata.joblib"),
        )
        with open(os.path.join(self.out_dir, "metrics.json"), "w") as fh:
            json.dump(self.metrics, fh, indent=2)

    def save_test_data(self, X_test_raw, y_test):
        """Write the unscaled hold-out split as test_data.csv for the app."""
        test_df = pd.DataFrame(X_test_raw, columns=self.feature_names)
        test_df[TARGET] = self.encoder.inverse_transform(y_test)
        test_df.to_csv(self.test_csv, index=False)
        print(f"\nSaved {len(test_df)} rows to {self.test_csv}")

    def print_comparison_table(self):
        """Print the metrics comparison table to the console."""
        print("\n=== Comparison Table ===")
        header = f"{'Model':<20}" + "".join(f"{k:>12}" for k in METRIC_KEYS)
        print(header)
        for name, m in self.metrics.items():
            row = f"{name:<20}" + "".join(f"{m[k]:>12.4f}" for k in METRIC_KEYS)
            print(row)

    def run(self):
        """Execute the full training pipeline end to end."""
        X, y = self.load_data()
        X_train, X_test, y_train, y_test, X_test_raw = self.split_and_scale(X, y)
        self.train(X_train, y_train, X_test, y_test)
        self.save_artifacts()
        self.save_test_data(X_test_raw, y_test)
        self.print_comparison_table()


def main():
    trainer = DryBeanModelTrainer()
    trainer.run()


if __name__ == "__main__":
    main()
