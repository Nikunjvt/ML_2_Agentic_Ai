"""Train, evaluate, and save an explainable churn classifier."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customer_churn.csv"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
MODEL_VERSION = "churn-logreg-v1"
TARGET = "churn"
DROP_COLUMNS = ["customer_id", TARGET]
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_calls_90d",
    "late_payments_12m",
    "usage_change_pct",
]
CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "internet_service",
    "paperless_billing",
    "senior_citizen",
]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run scripts/generate_dataset.py first."
        )

    frame = pd.read_csv(DATA_PATH)
    x = frame.drop(columns=DROP_COLUMNS)
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop=None),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=42),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    importance = sorted(
        (
            {
                "feature": name.replace("numeric__", "").replace("categorical__", ""),
                "coefficient": round(float(value), 4),
            }
            for name, value in zip(feature_names, coefficients)
        ),
        key=lambda item: abs(item["coefficient"]),
        reverse=True,
    )[:12]

    metrics = {
        "model_version": MODEL_VERSION,
        "dataset_rows": int(len(frame)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions)), 4),
        "recall": round(float(recall_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True
        ),
        "top_model_coefficients": importance,
    }
    artifact = {
        "pipeline": pipeline,
        "model_version": MODEL_VERSION,
        "feature_names": feature_names.tolist(),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    summary = {
        key: metrics[key] for key in ["accuracy", "precision", "recall", "roc_auc"]
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
