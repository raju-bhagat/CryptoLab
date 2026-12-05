
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TEST_FILE = DATA_DIR / "ai_test_predictions.csv"
OUTPUT_FILE = DATA_DIR / "ai_model_validation.csv"


def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "total_samples": len(actual),
        "accuracy_pct": accuracy_score(
            actual, predicted
        ) * 100,
        "balanced_accuracy_pct": balanced_accuracy_score(
            actual, predicted
        ) * 100,
        "precision_pct": precision_score(
            actual, predicted, zero_division=0
        ) * 100,
        "recall_pct": recall_score(
            actual, predicted, zero_division=0
        ) * 100,
        "f1_score_pct": f1_score(
            actual, predicted, zero_division=0
        ) * 100,
        "specificity_pct": (
            tn / (tn + fp) * 100 if tn + fp else 0
        ),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn)
    }


def validate_model():

    print("\n===== CryptoLab v4.1 Validator =====")

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            "Run ai_predictor.py first."
        )

    df = pd.read_csv(TEST_FILE)

    required = [
        "date",
        "actual_direction",
        "predicted_direction",
        "baseline_direction"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    for column in required[1:]:
        df[column] = (
            df[column]
            .astype(str)
            .str.upper()
            .str.strip()
        )

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce", utc=True
    )

    valid = df[
        df["actual_direction"].isin(["UP", "DOWN"]) &
        df["predicted_direction"].isin(["UP", "DOWN"]) &
        df["baseline_direction"].isin(["UP", "DOWN"]) &
        df["date"].notna()
    ].copy()

    if valid.empty:
        raise ValueError("No valid test predictions.")

    actual = valid["actual_direction"].map({
        "DOWN": 0,
        "UP": 1
    })

    ai = valid["predicted_direction"].map({
        "DOWN": 0,
        "UP": 1
    })

    baseline = valid["baseline_direction"].map({
        "DOWN": 0,
        "UP": 1
    })

    ai_metrics = calculate_metrics(actual, ai)
    baseline_metrics = calculate_metrics(actual, baseline)

    results = pd.DataFrame([
        {
            "model": "Majority Baseline",
            **baseline_metrics
        },
        {
            "model": "Improved Random Forest",
            **ai_metrics
        }
    ])

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nFINAL UNTOUCHED TEST COMPARISON")
    print(results.to_string(index=False))

    improvement = (
        ai_metrics["accuracy_pct"] -
        baseline_metrics["accuracy_pct"]
    )

    print(
        f"\nAI accuracy difference: {improvement:+.2f} percentage points"
    )

    if improvement > 0:
        print("AI has higher test accuracy than baseline.")
    elif improvement < 0:
        print("Baseline has higher test accuracy than AI.")
    else:
        print("Both models have equal test accuracy.")

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    validate_model()
