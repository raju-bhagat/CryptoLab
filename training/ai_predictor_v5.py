import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_FILE = DATA_DIR / "eth_prices.csv"
MODEL_FILE = MODEL_DIR / "eth_direction_model_v5.pkl"
TEST_FILE = DATA_DIR / "ai_test_predictions_v5.csv"
VALIDATION_FILE = DATA_DIR / "ai_model_validation_v5.csv"
PREDICTION_FILE = DATA_DIR / "ai_prediction.csv"

RANDOM_STATE = 42
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


def load_daily_prices():
    """Use the last available observation in each UTC calendar day."""
    raw = pd.read_csv(DATA_FILE)
    required = ["date", "price_usd", "volume_usd", "market_cap_usd"]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns in eth_prices.csv: {sorted(missing)}")

    raw["date"] = pd.to_datetime(raw["date"], utc=True, errors="coerce")
    for col in required[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.dropna(subset=required).sort_values("date")
    raw["day"] = raw["date"].dt.floor("D")

    # Last collected price/volume/market-cap observation for each UTC day.
    daily = (
        raw.groupby("day", as_index=False)
        .tail(1)
        .sort_values("day")
        .set_index("day")
    )
    daily.index.name = "date"
    return daily[["price_usd", "volume_usd", "market_cap_usd"]].copy()


def build_features(daily):
    close = daily["price_usd"]
    volume = daily["volume_usd"]
    market_cap = daily["market_cap_usd"]
    f = pd.DataFrame(index=daily.index)

    f["return_1d"] = close.pct_change(fill_method=None)
    f["return_3d"] = close.pct_change(3, fill_method=None)
    f["return_7d"] = close.pct_change(7, fill_method=None)
    for window in (7, 14, 30):
        f[f"sma_{window}_ratio"] = close / close.rolling(window).mean() - 1

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    f["ema_12_ratio"] = close / ema12 - 1
    f["ema_26_ratio"] = close / ema26 - 1

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    f["rsi_14"] = (100 - 100 / (1 + rs)).where(
        avg_loss != 0, np.where(avg_gain != 0, 100, 50)
    )

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_ratio"] = macd / close
    f["macd_signal_ratio"] = signal / close
    f["macd_hist_ratio"] = (macd - signal) / close
    daily_returns = close.pct_change(fill_method=None)
    f["volatility_7d"] = daily_returns.rolling(7).std()
    f["volatility_14d"] = daily_returns.rolling(14).std()
    f["volume_change"] = volume.pct_change(fill_method=None)
    f["volume_ma_ratio"] = volume / volume.rolling(7).mean() - 1
    f["market_cap_change"] = market_cap.pct_change(fill_method=None)
    return f.replace([np.inf, -np.inf], np.nan)


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "total_samples": len(y_true),
        "accuracy_pct": accuracy_score(y_true, y_pred) * 100,
        "balanced_accuracy_pct": balanced_accuracy_score(y_true, y_pred) * 100,
        "up_precision_pct": precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100,
        "up_recall_pct": recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100,
        "down_precision_pct": tn / (tn + fn) * 100 if (tn + fn) else 0,
        "down_recall_pct": tn / (tn + fp) * 100 if (tn + fp) else 0,
        "f1_score_pct": f1_score(y_true, y_pred, zero_division=0) * 100,
        "true_positive_up": int(tp),
        "false_positive_up": int(fp),
        "false_negative_up": int(fn),
        "true_negative_down": int(tn),
    }


def main():
    daily = load_daily_prices()
    if len(daily) < 100:
        raise ValueError(f"Need at least 100 distinct UTC daily records; found {len(daily)}.")

    features = build_features(daily)
    next_close = daily["price_usd"].shift(-1)
    next_date = pd.Series(daily.index, index=daily.index).shift(-1)
    consecutive_day = next_date.eq(pd.Series(daily.index + pd.Timedelta(days=1), index=daily.index))
    target = (next_close > daily["price_usd"]).where(consecutive_day & next_close.notna())

    dataset = features.copy()
    dataset["target"] = target
    dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()
    feature_cols = list(features.columns)

    if len(dataset) < 80:
        raise ValueError(f"Need at least 80 usable daily training rows; found {len(dataset)}.")

    X = dataset[feature_cols]
    y = dataset["target"].astype(int)

    # Chronological 70/15/15 split. The final test set is not used for tuning.
    n = len(dataset)
    train_end = int(n * .70)
    val_end = int(n * .85)
    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end + 1, val_end)
    test_idx = np.arange(val_end + 1, n)
    if min(len(train_idx), len(val_idx), len(test_idx)) < 10:
        raise ValueError("Not enough rows for chronological train/validation/test splits.")
    if y.iloc[train_idx].nunique() < 2 or y.iloc[val_idx].nunique() < 2:
        raise ValueError("Training and validation splits must each contain UP and DOWN labels.")

    configs = [
        {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 5},
        {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 5},
        {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 8},
    ]
    best_model, best_config, best_score = None, None, -1
    for config in configs:
        candidate = RandomForestClassifier(
            **config, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        )
        candidate.fit(X.iloc[train_idx], y.iloc[train_idx])
        score = balanced_accuracy_score(
            y.iloc[val_idx], candidate.predict(X.iloc[val_idx])
        )
        if score > best_score:
            best_model, best_config, best_score = candidate, config, score

    fit_idx = np.concatenate([train_idx, val_idx])
    holdout = RandomForestClassifier(
        **best_config, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    holdout.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    test_pred = holdout.predict(X.iloc[test_idx])

    test = pd.DataFrame({
        "prediction_date": dataset.index[test_idx].astype(str),
        "actual_direction": y.iloc[test_idx].map({0: "DOWN", 1: "UP"}).values,
        "predicted_direction": pd.Series(test_pred, index=range(len(test_pred))).map({0: "DOWN", 1: "UP"}).values,
    })
    test.to_csv(TEST_FILE, index=False)

    test_metrics = metrics(y.iloc[test_idx], test_pred)
    pd.DataFrame([{
        "model": "Random Forest V5.0 - next calendar day",
        **test_metrics,
        "validation_balanced_accuracy_pct": best_score * 100,
        "selected_parameters": str(best_config),
    }]).to_csv(VALIDATION_FILE, index=False)

    # Production research model is retrained on every usable labelled daily row.
    production = RandomForestClassifier(
        **best_config, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    production.fit(X, y)
    joblib.dump({
        "model": production,
        "features": feature_cols,
        "training_records": len(X),
        "last_training_date": str(dataset.index[-1]),
        "selected_parameters": best_config,
        "target": "next UTC calendar day's daily close versus prediction-day daily close",
        "version": "5.0",
    }, MODEL_FILE)

    # Latest row may be today's partial daily candle; its prediction is for tomorrow's UTC date.
    latest_day = daily.index[-1]
    latest_features = features.iloc[[-1]]
    if latest_features.isna().any().any():
        raise ValueError("Latest daily feature row contains missing values; prediction not created.")

    probs = production.predict_proba(latest_features[feature_cols])[0]
    class_probs = dict(zip(production.classes_, probs))
    up = float(class_probs.get(1, 0) * 100)
    down = float(class_probs.get(0, 0) * 100)
    direction = "UP" if up >= down else "DOWN"

    prediction = pd.DataFrame([{
        "prediction_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
        "prediction_date": latest_day.isoformat(),
        "target_date": (latest_day + pd.Timedelta(days=1)).isoformat(),
        "reference_price_usd": float(daily["price_usd"].iloc[-1]),
        "latest_price_usd": float(daily["price_usd"].iloc[-1]),
        "predicted_direction": direction,
        "up_probability_pct": up,
        "down_probability_pct": down,
        "model": "Random Forest V5.0",
        "status": "PENDING",
    }])
    prediction.to_csv(PREDICTION_FILE, index=False)

    print("\nCryptoLab V5.0 - NEXT CALENDAR DAY")
    print(f"Distinct UTC days: {len(daily)} | Labeled consecutive days: {len(dataset)}")
    print(f"Final test accuracy: {test_metrics['accuracy_pct']:.2f}%")
    print(f"Final test balanced accuracy: {test_metrics['balanced_accuracy_pct']:.2f}%")
    print("\nNew prediction:")
    print(prediction.to_string(index=False))
    print(f"\nSaved model: {MODEL_FILE}")
    print(f"Saved test results: {TEST_FILE}")
    print(f"Saved validation: {VALIDATION_FILE}")
    print("\nRun ai_prediction_tracker_v5.py to update permanent prediction history.")


if __name__ == "__main__":
    main()
