
import sys
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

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

DATA_FILE = DATA_DIR / "eth_prices.csv"
FEATURE_FILE = BASE_DIR / "training" / "advanced_model_validation.py"

OUTPUT_FILE = DATA_DIR / "random_forest_final_predictions.csv"

TEST_SIZE = 60
RANDOM_STATE = 42


def main():

    print("=" * 65)
    print("CRYPTOLAB - INDEPENDENT RANDOM FOREST FINAL TEST")
    print("=" * 65)

    sys.path.insert(0, str(FEATURE_FILE.parent))

    from advanced_model_validation import build_features

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    for col in ["price_usd", "volume_usd", "market_cap_usd"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    df["day"] = df["date"].dt.floor("D")

    daily = (
        df.groupby("day", as_index=False)
        .agg({
            "price_usd": "last",
            "volume_usd": "last",
            "market_cap_usd": "last"
        })
        .sort_values("day")
        .reset_index(drop=True)
    )

    features = build_features(daily)

    next_close = daily["price_usd"].shift(-1)

    target = (
        (next_close > daily["price_usd"])
        .where(next_close.notna())
    )

    dataset = features.copy()

    dataset["target"] = target
    dataset["date"] = daily["day"]

    dataset = (
        dataset.replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )

    feature_columns = list(features.columns)

    X = dataset[feature_columns]
    y = dataset["target"].astype(int)

    dates = dataset["date"]

    if len(dataset) <= TEST_SIZE + 100:
        raise ValueError("Insufficient observations.")

    split = len(dataset) - TEST_SIZE

    X_train = X.iloc[:split]
    y_train = y.iloc[:split]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    test_dates = dates.iloc[split:]

    print("\nDATASET")
    print("Total observations:", len(dataset))
    print("Training observations:", len(X_train))
    print("Final test observations:", len(X_test))

    print(
        "Training period:",
        dates.iloc[0],
        "to",
        dates.iloc[split - 1]
    )

    print(
        "Testing period:",
        test_dates.iloc[0],
        "to",
        test_dates.iloc[-1]
    )

    if y_train.nunique() != 2:
        raise ValueError("Training data needs both classes.")

    models = {

        "Original Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Optimized Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Majority Baseline": DummyClassifier(
            strategy="most_frequent"
        )
    }

    all_results = []
    all_predictions = []

    print("\nFINAL TEST RESULTS")

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        metrics = {
            "model": name,
            "total_samples": len(y_test),

            "accuracy_pct": accuracy_score(
                y_test, predictions
            ) * 100,

            "balanced_accuracy_pct": balanced_accuracy_score(
                y_test, predictions
            ) * 100,

            "precision_pct": precision_score(
                y_test, predictions, zero_division=0
            ) * 100,

            "recall_pct": recall_score(
                y_test, predictions, zero_division=0
            ) * 100,

            "f1_score_pct": f1_score(
                y_test, predictions, zero_division=0
            ) * 100,

            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        }

        all_results.append(metrics)

        print("\n", name)

        for key, value in metrics.items():

            if key != "model":
                print(f"{key}: {value:.2f}")

        for i, prediction in enumerate(predictions):

            all_predictions.append({
                "date": str(test_dates.iloc[i]),
                "model": name,
                "actual": int(y_test.iloc[i]),
                "predicted": int(prediction)
            })

    results = pd.DataFrame(all_results)

    predictions_df = pd.DataFrame(all_predictions)

    results.to_csv(
        DATA_DIR / "random_forest_final_test_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        results[
            [
                "model",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "precision_pct",
                "recall_pct",
                "f1_score_pct"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nFILES SAVED:")
    print(DATA_DIR / "random_forest_final_test_metrics.csv")
    print(OUTPUT_FILE)

    print("\nIndependent final testing completed.")

    print(
        "\nIMPORTANT: Do not use this test period repeatedly "
        "to tune model parameters."
    )


if __name__ == "__main__":
    main()
