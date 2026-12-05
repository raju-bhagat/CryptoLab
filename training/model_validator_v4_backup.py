
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TEST_FILE = DATA_DIR / "ai_test_predictions.csv"
OUTPUT_FILE = DATA_DIR / "ai_model_validation.csv"


def validate_model():

    if not TEST_FILE.exists():
        print("AI test predictions not found.")
        return

    df = pd.read_csv(TEST_FILE)

    df["actual_direction"] = (
        df["actual_direction"].str.upper().str.strip()
    )

    df["predicted_direction"] = (
        df["predicted_direction"].str.upper().str.strip()
    )

    df = df[
        df["actual_direction"].isin(["UP", "DOWN"]) &
        df["predicted_direction"].isin(["UP", "DOWN"])
    ].copy()

    if df.empty:
        print("No valid predictions.")
        return

    actual = df["actual_direction"]
    predicted = df["predicted_direction"]

    tp = ((actual == "UP") & (predicted == "UP")).sum()
    fp = ((actual == "DOWN") & (predicted == "UP")).sum()
    fn = ((actual == "UP") & (predicted == "DOWN")).sum()
    tn = ((actual == "DOWN") & (predicted == "DOWN")).sum()

    accuracy = (tp + tn) / len(df)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    specificity = (
        tn / (tn + fp) if tn + fp else 0
    )

    results = pd.DataFrame([{
        "total_samples": len(df),
        "accuracy_pct": accuracy * 100,
        "precision_pct": precision * 100,
        "recall_pct": recall * 100,
        "f1_score_pct": f1 * 100,
        "specificity_pct": specificity * 100,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn)
    }])

    results.to_csv(OUTPUT_FILE, index=False)

    print("\n===== CryptoLab Model Validation =====")
    print(results.to_string(index=False))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    validate_model()
