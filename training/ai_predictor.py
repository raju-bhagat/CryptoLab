
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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
MODEL_DIR = BASE_DIR / "models"

DATA_FILE = DATA_DIR / "eth_prices.csv"
MODEL_FILE = MODEL_DIR / "eth_direction_model.pkl"
TEST_FILE = DATA_DIR / "ai_test_predictions.csv"
VALIDATION_FILE = DATA_DIR / "ai_model_validation.csv"
PREDICTION_FILE = DATA_DIR / "ai_prediction.csv"

RANDOM_STATE = 42

MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("CRYPTOLAB V4.1 - CHRONOLOGICAL AI VALIDATION")
print("=" * 60)


def build_features(df):
    close = df["price_usd"]
    volume = df["volume_usd"]
    market_cap = df["market_cap_usd"]

    features = pd.DataFrame(index=df.index)

    features["return_1d"] = close.pct_change(fill_method=None)
    features["return_3d"] = close.pct_change(3, fill_method=None)
    features["return_7d"] = close.pct_change(7, fill_method=None)

    features["sma_7_ratio"] = (
        close / close.rolling(7).mean() - 1
    )
    features["sma_14_ratio"] = (
        close / close.rolling(14).mean() - 1
    )
    features["sma_30_ratio"] = (
        close / close.rolling(30).mean() - 1
    )
    # Additional long-term trend feature
    sma50 = close.rolling(50).mean()
    features["sma_50_ratio"] = close / sma50 - 1

    # Bollinger Band features
    bb_middle = close.rolling(20).mean()
    bb_std = close.rolling(20).std()

    bb_upper = bb_middle + (2 * bb_std)
    bb_lower = bb_middle - (2 * bb_std)

    features["bb_width_pct"] = (
        (bb_upper - bb_lower) / bb_middle
    )

    band_range = bb_upper - bb_lower

    features["bb_position"] = (
        (close - bb_lower) / band_range
    ).where(band_range != 0)

    # Additional momentum features
    features["roc_10"] = close.pct_change(
        10, fill_method=None
    )

    features["roc_20"] = close.pct_change(
        20, fill_method=None
    )

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    features["ema_12_ratio"] = close / ema12 - 1
    features["ema_26_ratio"] = close / ema26 - 1

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    features["rsi_14"] = (
        100 - 100 / (1 + rs)
    ).where(
        avg_loss != 0,
        np.where(avg_gain != 0, 100, 50)
    )

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    features["macd_ratio"] = macd / close
    features["macd_signal_ratio"] = signal / close
    features["macd_hist_ratio"] = (macd - signal) / close

    features["volatility_7d"] = (
        close.pct_change(fill_method=None).rolling(7).std()
    )

    features["volatility_14d"] = (
        close.pct_change(fill_method=None).rolling(14).std()
    )

    features["volume_change"] = volume.pct_change(
        fill_method=None
    )

    features["volume_ma_ratio"] = (
        volume / volume.rolling(7).mean() - 1
    )

    features["market_cap_change"] = market_cap.pct_change(
        fill_method=None
    )

    return features.replace([np.inf, -np.inf], np.nan)


def calculate_metrics(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "total_samples": len(actual),
        "accuracy_pct": accuracy_score(actual, predicted) * 100,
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


def main():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = [
        "date",
        "price_usd",
        "volume_usd",
        "market_cap_usd"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=required)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )

    if len(df) < 100:
        raise ValueError("At least 100 price records required.")

    features = build_features(df)

    # Target: next day's direction.
    next_close = df["price_usd"].shift(-1)

    target = (
        (next_close > df["price_usd"])
        .where(next_close.notna())
    )

    dataset = features.copy()
    dataset["target"] = target

    dataset["date"] = df["date"]

    # Keep a separate latest row for the next-day estimate.
    latest_features = features.iloc[[-1]].copy()
    latest_date = df["date"].iloc[-1]
    latest_price = df["price_usd"].iloc[-1]

    dataset = (
        dataset.replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )

    feature_columns = list(features.columns)

    X = dataset[feature_columns]
    y = dataset["target"].astype(int)
    dates = dataset["date"]

    print(f"\nUsable labeled records: {len(dataset)}")
    print(f"Feature count: {len(feature_columns)}")

    if len(dataset) < 80:
        raise ValueError("Insufficient labeled observations.")

    # -------------------------------------------------
    # CHRONOLOGICAL 70 / 15 / 15 SPLIT
    # One observation is embargoed at each boundary.
    # -------------------------------------------------

    n = len(dataset)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train_idx = np.arange(0, train_end)

    # Skip one row at the train/validation boundary.
    validation_start = train_end + 1

    validation_idx = np.arange(
        validation_start, validation_end
    )

    # Skip one row at the validation/test boundary.
    test_start = validation_end + 1

    test_idx = np.arange(test_start, n)

    if (
        len(train_idx) < 30
        or len(validation_idx) < 10
        or len(test_idx) < 10
    ):
        raise ValueError("Insufficient observations in a split.")

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[validation_idx], y.iloc[validation_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Final test:", len(X_test))
    print("Embargo rows: 2")

    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError(
            "Training and validation must contain both classes."
        )

        # -------------------------------------------------
    # BASELINE
    # Majority class learned from training data only.
    # -------------------------------------------------

    baseline_class = int(y_train.mode().iloc[0])

    baseline_val = np.full(len(y_val), baseline_class)

    baseline_val_score = balanced_accuracy_score(
        y_val, baseline_val
    )

    # -------------------------------------------------
    # MODEL SELECTION
    # Validation data only. Test data is untouched.
    # -------------------------------------------------

    candidates = [
        {
            "n_estimators": 200,
            "max_depth": 3,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 300,
            "max_depth": 4,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 300,
            "max_depth": 5,
            "min_samples_leaf": 8
        }
    ]

    best_model = None
    best_config = None
    best_score = -1

    print("\nVALIDATION MODEL SELECTION")

    for config in candidates:

        candidate = RandomForestClassifier(
            **config,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        candidate.fit(X_train, y_train)

        val_prediction = candidate.predict(X_val)

        score = balanced_accuracy_score(
            y_val, val_prediction
        )

        print(
            f"Configuration: {config} | "
            f"Validation balanced accuracy: {score:.2%}"
        )

        if score > best_score:
            best_score = score
            best_model = candidate
            best_config = config

    print("\nSelected configuration:", best_config)

    # -------------------------------------------------
    # FINAL TEST
    # Retrain selected configuration on train + validation.
    # The test set is not used for fitting or tuning.
    # -------------------------------------------------

    fit_idx = np.concatenate([
        train_idx,
        validation_idx
    ])

    X_fit = X.iloc[fit_idx]
    y_fit = y.iloc[fit_idx]

    final_model = RandomForestClassifier(
        **best_config,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    final_model.fit(X_fit, y_fit)

    ai_test_prediction = final_model.predict(X_test)

    # Baseline uses the majority class from train + validation.
    final_baseline_class = int(y_fit.mode().iloc[0])

    baseline_test_prediction = np.full(
        len(y_test), final_baseline_class
    )

    ai_metrics = calculate_metrics(
        y_test, ai_test_prediction
    )

    baseline_metrics = calculate_metrics(
        y_test, baseline_test_prediction
    )

    # -------------------------------------------------
    # SAVE TEST PREDICTIONS
    # -------------------------------------------------

    test_results = pd.DataFrame({
        "date": dates.iloc[test_idx].astype(str).values,
        "actual_direction": y_test.map({
            0: "DOWN", 1: "UP"
        }).values,
        "predicted_direction": pd.Series(
            ai_test_prediction
        ).map({
            0: "DOWN", 1: "UP"
        }).values,
        "baseline_direction": pd.Series(
            baseline_test_prediction
        ).map({
            0: "DOWN", 1: "UP"
        }).values
    })

    test_results.to_csv(TEST_FILE, index=False)

    # -------------------------------------------------
    # SAVE COMPARISON METRICS
    # -------------------------------------------------

    comparison = pd.DataFrame([
        {"model": "Majority Baseline", **baseline_metrics},
        {"model": "Improved Random Forest", **ai_metrics}
    ])

    comparison["validation_balanced_accuracy_pct"] = [
        baseline_val_score * 100,
        best_score * 100
    ]

    comparison["selected_parameters"] = [
        "Majority class",
        str(best_config)
    ]

    comparison.to_csv(VALIDATION_FILE, index=False)

    # -------------------------------------------------
       # Save frozen evaluation model
    HOLDOUT_MODEL_FILE = (
        MODEL_DIR / "eth_direction_model_holdout.pkl"
    )

    joblib.dump({
        "model": final_model,
        "features": feature_columns,
        "training_records": len(X_fit),
        "last_training_date": str(dates.iloc[fit_idx[-1]]),
        "selected_parameters": best_config,
        "purpose": "untouched_test_evaluation"
    }, HOLDOUT_MODEL_FILE)

    # -------------------------------------------------
    # SAVE HOLDOUT MODEL
    # This model excludes the final test observations.
    # -------------------------------------------------

    HOLDOUT_MODEL_FILE = (
        MODEL_DIR / "eth_direction_model_holdout.pkl"
    )

    joblib.dump({
        "model": final_model,
        "features": feature_columns,
        "training_records": len(X_fit),
        "last_training_date": str(dates.iloc[fit_idx[-1]]),
        "selected_parameters": best_config,
        "purpose": "untouched_test_evaluation"
    }, HOLDOUT_MODEL_FILE)

    # -------------------------------------------------
    # TRAIN PRODUCTION RESEARCH MODEL
    # Uses all labeled historical observations.
    # Hyperparameters were selected using validation only.
    # -------------------------------------------------

    production_model = RandomForestClassifier(
        **best_config,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    production_model.fit(X, y)

    joblib.dump({
        "model": production_model,
        "features": feature_columns,
        "training_records": len(X),
        "last_training_date": str(dates.iloc[-1]),
        "selected_parameters": best_config,
        "purpose": "latest_research_prediction"
    }, MODEL_FILE)

    print("Holdout model saved:", HOLDOUT_MODEL_FILE)
    print("Production model saved:", MODEL_FILE)

    # -------------------------------------------------
    # LATEST NEXT-DAY ESTIMATE
    # -------------------------------------------------

    if latest_features.isna().any().any():
        print("\nLatest prediction unavailable: missing features.")

    else:
        probabilities = production_model.predict_proba(
            latest_features[feature_columns]
        )[0]

        class_probabilities = dict(
            zip(production_model.classes_, probabilities)
        )

        up_probability = class_probabilities.get(1, 0) * 100
        down_probability = class_probabilities.get(0, 0) * 100

        direction = (
            "UP" if up_probability >= down_probability
            else "DOWN"
        )

        prediction_output = pd.DataFrame([{
            "data_date": str(latest_date),
            "latest_price_usd": latest_price,
            "predicted_direction": direction,
            "up_probability_pct": up_probability,
            "down_probability_pct": down_probability,
            "model": "Random Forest v4.1"
        }])

        prediction_output.to_csv(
            PREDICTION_FILE,
            index=False
        )

        print("\nLatest prediction:")
        print(prediction_output.to_string(index=False))

    # -------------------------------------------------
    # DISPLAY RESULTS
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("CRYPTOLAB V4.1 FINAL TEST RESULTS")
    print("=" * 60)

    print(comparison.to_string(index=False))

    print("\nTest confusion matrix (DOWN, UP):")
    print(confusion_matrix(
        y_test,
        ai_test_prediction,
        labels=[0, 1]
    ))

    print("\nSaved:")
    print(TEST_FILE)
    print(VALIDATION_FILE)
    print(MODEL_FILE)

    print("\nCryptoLab v4.1 completed.")


if __name__ == "__main__":
    main()

