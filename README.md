# Dry Bean Multiclass Classification — ML Assignment 2

M.Tech (AIML / DSE) · Machine Learning · Assignment 2

An end-to-end machine learning project that trains **five** classification
models on the **UCI Dry Bean** dataset and serves them through an interactive
**Streamlit** web application.

---

## a. Problem statement

Given 16 morphological measurements (area, perimeter, axis lengths, shape
factors, etc.) extracted from images of dried beans, **predict the bean
variety**. This is a **multiclass classification** problem with **7 classes**.
Automatic classification of bean varieties supports quality grading and seed
sorting in agriculture, where manual inspection is slow and inconsistent.

---

## b. Dataset description

- **Source:** UCI Machine Learning Repository — *Dry Bean Dataset*
  (<https://archive.ics.uci.edu/dataset/602/dry+bean+dataset>).
- **Instances:** 13,611 (well above the 500 minimum).
- **Features:** 16 numeric features (above the 12 minimum) — `Area`,
  `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`,
  `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`,
  `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`,
  `ShapeFactor4`.
- **Target:** `Class` — 7 bean varieties: **BARBUNYA, BOMBAY, CALI, DERMASON,
  HOROZ, SEKER, SIRA**.
- **Class distribution:** DERMASON 3546, SIRA 2636, SEKER 2027, HOROZ 1928,
  CALI 1630, BARBUNYA 1322, BOMBAY 522 (moderately imbalanced).
- **Missing values:** none.
- **Preprocessing:** labels encoded with `LabelEncoder`; features standardised
  with `StandardScaler` (fitted on the training split only); an 80/20
  **stratified** train/test split (`random_state=42`). The 20% hold-out
  (2,723 rows) is saved as [`test_data.csv`](test_data.csv) and is what the
  Streamlit app evaluates.

---

## c. GitHub Repository Link

`(https://github.com/2025ad05057-alt/machinelearning_assignment_2/edit/main/README.md)`

> The repository contains the complete source code, `requirements.txt`,
> this `README.md`, the test data (`test_data.csv`) and the `model/` folder
> with the training script and all saved models.

---

## d. Models used

All five models were trained on the **same** dataset and split, and evaluated
on the identical 20% hold-out set. Metrics for the multiclass setting use
**weighted** averaging; **AUC** is computed one-vs-rest (`multi_class="ovr"`,
weighted).

### Comparison table (evaluation metrics)

| ML Model Name             | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
| ------------------------- | -------- | ------ | --------- | ------ | ------ | ------ |
| Logistic Regression       | 0.9214   | 0.9934 | 0.9222    | 0.9214 | 0.9216 | 0.9050 |
| Decision Tree             | 0.9023   | 0.9523 | 0.9026    | 0.9023 | 0.9024 | 0.8819 |
| kNN                       | 0.9185   | 0.9859 | 0.9193    | 0.9185 | 0.9186 | 0.9014 |
| Naive Bayes               | 0.8979   | 0.9902 | 0.9007    | 0.8979 | 0.8981 | 0.8773 |
| Random Forest (Ensemble)  | 0.9207   | 0.9922 | 0.9206    | 0.9207 | 0.9206 | 0.9041 |

*(Reproducible via `python model/train_models.py`; exact values are also stored
in [`model/metrics.json`](model/metrics.json).)*

### Observations about model performance

| ML Model Name            | Observation about model performance |
| ------------------------ | ----------------------------------- |
| Logistic Regression      | **Best overall.** After standardisation the classes are close to linearly separable in the 16-D feature space, so a linear model generalises extremely well — top accuracy (0.9214), the highest AUC (0.9934) and the best MCC (0.9050), with no overfitting. |
| Decision Tree            | **Weakest of the five.** A single tree (depth 12) captures axis-aligned splits but overfits noisy boundaries between the visually similar SIRA/DERMASON/SEKER beans, giving the lowest accuracy (0.9023) and a much lower AUC (0.9523) because its probability estimates are poorly calibrated. |
| kNN                      | **Strong.** With `k=11` on scaled features, distance-based voting works well (accuracy 0.9185, AUC 0.9859). Slightly behind the linear/ensemble models and sensitive to the feature scaling that was applied. |
| Naive Bayes              | **Good AUC, lowest accuracy.** GaussianNB is fast and gives a high AUC (0.9902), but its feature-independence assumption is violated (area, perimeter and the shape factors are strongly correlated), so hard-label accuracy (0.8979) and MCC (0.8773) trail the others. |
| Random Forest (Ensemble) | **Nearly tied for first.** 300 trees remove the single-tree variance and recover almost all of Logistic Regression's performance (accuracy 0.9207, AUC 0.9922, MCC 0.9041) — the most robust non-linear model here. |
| **Overall Winner**       | **Logistic Regression** — highest Accuracy, AUC, F1 and MCC, while being the simplest and fastest to train. Random Forest is a very close second and would be preferred if the class boundaries were more non-linear. |

---

## Project structure

```
ml-assignment-2/
├── app.py                 # Streamlit web application
├── requirements.txt       # Pinned dependencies
├── README.md              # This file
├── test_data.csv          # 20% hold-out split (uploaded to the app)
├── dry_bean_dataset.csv   # Full dataset (for reproducibility)
└── model/
    ├── train_models.py    # Trains & saves all 5 models + scaler/encoder
    ├── metrics.json        # Saved evaluation metrics
    ├── scaler.joblib
    ├── label_encoder.joblib
    ├── metadata.joblib
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    └── random_forest.joblib
```

---

## How to run locally

```bash
# 1. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) retrain the models — regenerates model/*.joblib and test_data.csv
python model/train_models.py

# 3. Launch the app
streamlit run app.py
```

Then open the local URL Streamlit prints (usually <http://localhost:8501>).

---

## Streamlit app features

- **CSV upload** of test data (or use the bundled `test_data.csv`).
- **Model selection dropdown** for all five classifiers.
- **Evaluation metrics** displayed as metric cards (Accuracy, AUC, Precision,
  Recall, F1, MCC).
- **Confusion matrix** heatmap **and** full **classification report**.
- A **model comparison** tab that scores every model on the uploaded data,
  plus downloadable predictions.

---

## Live Streamlit App Link

`<add your Streamlit Community Cloud URL here after deployment>`

---

## Reproducibility

All randomness is fixed with `random_state=42`. Re-running
`python model/train_models.py` regenerates identical models, metrics and the
`test_data.csv` hold-out split.
