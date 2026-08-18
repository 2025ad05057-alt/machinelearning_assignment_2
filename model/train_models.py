"""
Train and persist five classification models on the UCI Dry Bean dataset.

Run from the project root:
    python model/train_models.py

Outputs (written to the ``model/`` directory):
    - scaler.joblib             StandardScaler fitted on the training split
    - label_encoder.joblib      LabelEncoder for the 7 bean classes
    - metadata.joblib           feature names, target name, class labels
    - logistic_regression.joblib
    - decision_tree.joblib
    - knn.joblib
    - naive_bayes.joblib
    - random_forest.joblib
    - metrics.json              evaluation metrics for every model

It also writes ``test_data.csv`` to the project root. That file is the
hold-out split which the Streamlit app consumes for evaluation.
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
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

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=11),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE
    ),
}

# Short file names used to persist each fitted estimator.
FILE_NAMES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "kNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest": "random_forest.joblib",
}


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return the six required metrics for a multiclass problem."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def main() -> None:
    df = pd.read_csv(DATA_CSV)
    feature_names = [c for c in df.columns if c != TARGET]

    X = df[feature_names].values
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    metrics = {}
    for name, model in MODELS.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_proba = model.predict_proba(X_test_s)
        metrics[name] = compute_metrics(y_test, y_pred, y_proba)
        joblib.dump(model, os.path.join(HERE, FILE_NAMES[name]))
        print(f"Trained {name:<20} accuracy={metrics[name]['Accuracy']:.4f}")

    joblib.dump(scaler, os.path.join(HERE, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(HERE, "label_encoder.joblib"))
    joblib.dump(
        {
            "feature_names": feature_names,
            "target": TARGET,
            "classes": list(encoder.classes_),
            "file_names": FILE_NAMES,
        },
        os.path.join(HERE, "metadata.joblib"),
    )

    with open(os.path.join(HERE, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    # Persist the hold-out split (original, unscaled feature values + label)
    # so it can be uploaded to the Streamlit app for evaluation.
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df[TARGET] = encoder.inverse_transform(y_test)
    test_df.to_csv(TEST_CSV, index=False)
    print(f"\nSaved {len(test_df)} rows to {TEST_CSV}")

    # Pretty comparison table in the console.
    print("\n=== Comparison Table ===")
    header = f"{'Model':<20}" + "".join(f"{m:>12}" for m in
                                        ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"])
    print(header)
    for name, m in metrics.items():
        row = f"{name:<20}" + "".join(f"{m[k]:>12.4f}" for k in
                                      ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"])
        print(row)


if __name__ == "__main__":
    main()
