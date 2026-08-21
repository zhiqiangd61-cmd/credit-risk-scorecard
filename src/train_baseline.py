"""Train a reproducible logistic-regression baseline for Give Me Some Credit."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "cs-training.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline"
TARGET = "SeriousDlqin2yrs"
ID_COLUMN = "Unnamed: 0"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def ks_statistic(y_true: pd.Series, probability: pd.Series) -> tuple[float, float]:
    """Return maximum KS statistic and its probability threshold."""
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, probability
    )
    ks_values = true_positive_rate - false_positive_rate
    best_index = int(ks_values.argmax())
    return float(ks_values[best_index]), float(thresholds[best_index])


def main() -> None:
    data = pd.read_csv(TRAIN_PATH)
    data = data.drop(columns=[ID_COLUMN])

    features = data.drop(columns=[TARGET])
    target = data[TARGET]
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    probability = pipeline.predict_proba(x_valid)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    ks, ks_threshold = ks_statistic(y_valid, probability)
    matrix = confusion_matrix(y_valid, prediction)

    metrics = {
        "model": "LogisticRegression",
        "data": {
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_valid)),
            "features": list(features.columns),
            "validation_bad_rate": float(y_valid.mean()),
            "split": "80/20 stratified",
            "random_state": RANDOM_STATE,
        },
        "preprocessing": {
            "missing_values": "median imputation fitted on training split only",
            "scaling": "StandardScaler fitted on training split only",
        },
        "metrics": {
            "roc_auc": float(roc_auc_score(y_valid, probability)),
            "pr_auc": float(average_precision_score(y_valid, probability)),
            "ks": ks,
            "ks_threshold": ks_threshold,
            "threshold": 0.5,
            "precision": float(precision_score(y_valid, prediction, zero_division=0)),
            "recall": float(recall_score(y_valid, prediction, zero_division=0)),
            "confusion_matrix": {
                "tn": int(matrix[0, 0]),
                "fp": int(matrix[0, 1]),
                "fn": int(matrix[1, 0]),
                "tp": int(matrix[1, 1]),
            },
        },
        "versions": {
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, OUTPUT_DIR / "logistic_regression_pipeline.joblib")
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
