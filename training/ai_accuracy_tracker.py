
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TEST_FILE = DATA_DIR / "ai_test_predictions.csv"
LIVE_FILE = DATA_DIR / "ai_prediction.csv"

EVALUATED_FILE = DATA_DIR / "ai_evaluated_predictions.csv"
SUMMARY_FILE = DATA_DIR / "ai_accuracy_summary.csv"


def calculate_accuracy():

    print("\n========== CryptoLab AI Accuracy Tracker ==========\n")

    if not TEST_FILE.exists():
        print("ERROR: AI test predictions file not found.")
        return

    df = pd.read_csv(TEST_FILE)

    required = [
        "actual_direction",
        "predicted_direction",
        "date"
    ]

    if not all(col in df.columns for col in required):
        print("ERROR: Required columns are missing.")
        return

    df["actual_direction"] = (
        df["actual_direction"].astype(str).str.upper().str.strip()
    )

    df["predicted_direction"] = (
        df["predicted_direction"].astype(str).str.upper().str.strip()
    )

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce", utc=True
    )

    valid = df[
        df["actual_direction"].isin(["UP", "DOWN"]) &
        df["predicted_direction"].isin(["UP", "DOWN"]) &
        df["date"].notna()
    ].copy()

    if valid.empty:
        print("ERROR: No valid prediction records.")
        return

    # Evaluate predictions
    valid["correct"] = (
        valid["actual_direction"] ==
        valid["predicted_direction"]
    )

    total = len(valid)
    correct = int(valid["correct"].sum())
    incorrect = total - correct

    accuracy = correct / total * 100

    # Confusion matrix
    up_actual_up = len(valid[
        (valid["actual_direction"] == "UP") &
        (valid["predicted_direction"] == "UP")
    ])

    up_actual_down = len(valid[
        (valid["actual_direction"] == "UP") &
        (valid["predicted_direction"] == "DOWN")
    ])

    down_actual_down = len(valid[
        (valid["actual_direction"] == "DOWN") &
        (valid["predicted_direction"] == "DOWN")
    ])

    down_actual_up = len(valid[
        (valid["actual_direction"] == "DOWN") &
        (valid["predicted_direction"] == "UP")
    ])

    # Prediction precision
    predicted_up = up_actual_up + down_actual_up
    predicted_down = down_actual_down + up_actual_down

    up_precision = (
        up_actual_up / predicted_up * 100
        if predicted_up else 0
    )

    down_precision = (
        down_actual_down / predicted_down * 100
        if predicted_down else 0
    )

    # Majority-class baseline
    majority_baseline = (
        valid["actual_direction"].value_counts().max()
        / total * 100
    )

    # Save evaluated predictions
    valid.to_csv(EVALUATED_FILE, index=False)

    # Save summary
    summary = pd.DataFrame([{
        "total_predictions": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy_pct": accuracy,
        "up_precision_pct": up_precision,
        "down_precision_pct": down_precision,
        "majority_baseline_pct": majority_baseline,
        "up_actual_up_predicted": up_actual_up,
        "up_actual_down_predicted": up_actual_down,
        "down_actual_down_predicted": down_actual_down,
        "down_actual_up_predicted": down_actual_up
    }])

    summary.to_csv(SUMMARY_FILE, index=False)

    # Display results
    print(f"Total predictions: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {incorrect}")

    print(f"\nOverall accuracy: {accuracy:.2f}%")
    print(f"UP precision: {up_precision:.2f}%")
    print(f"DOWN precision: {down_precision:.2f}%")
    print(f"Majority baseline: {majority_baseline:.2f}%")

    print("\nConfusion Matrix:")
    print("                    Predicted UP    Predicted DOWN")
    print(f"Actual UP           {up_actual_up:<15} {up_actual_down}")
    print(f"Actual DOWN         {down_actual_up:<15} {down_actual_down}")

    print("\nSaved files:")
    print(EVALUATED_FILE)
    print(SUMMARY_FILE)

    # Latest prediction is not yet evaluated
    if LIVE_FILE.exists():
        live = pd.read_csv(LIVE_FILE)

        if not live.empty:
            print("\nLatest AI prediction:")
            print(live.iloc[0].to_dict())
            print("Status: WAITING FOR FUTURE MARKET OUTCOME")


if __name__ == "__main__":
    calculate_accuracy()
