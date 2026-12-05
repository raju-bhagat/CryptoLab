
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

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

COMPARISON_FILE = DATA_DIR / "advanced_model_comparison.csv"
PREDICTIONS_FILE = DATA_DIR / "advanced_walk_forward_predictions.csv"
CONFUSION_FILE = DATA_DIR / "advanced_confusion_matrices.csv"

RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 30


def build_features(df):

    close = df["price_usd"]
    volume = df["volume_usd"]
    market_cap = df["market_cap_usd"]

    features = pd.DataFrame(index=df.index)

    # RETURNS AND MOMENTUM

    returns = close.pct_change(fill_method=None)

    for period in [1, 3, 7, 14]:
        features[f"return_{period}d"] = (
            close.pct_change(period, fill_method=None)
        )

    for period in [3, 7, 14]:
        features[f"momentum_{period}d"] = (
            close / close.shift(period) - 1
        )

    # MOVING AVERAGES

    for period in [7, 14, 20, 30, 50]:
        sma = close.rolling(period).mean()

        features[f"sma_{period}_ratio"] = (
            close / sma - 1
        )

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    features["ema_12_ratio"] = close / ema12 - 1
    features["ema_26_ratio"] = close / ema26 - 1

    # RSI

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

    # MACD

    macd = ema12 - ema26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    features["macd_ratio"] = macd / close
    features["macd_signal_ratio"] = signal / close
    features["macd_hist_ratio"] = (macd - signal) / close

    # BOLLINGER BANDS

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std

    features["bollinger_width"] = (
        (upper - lower) / middle
    )

    features["bollinger_position"] = (
        (close - lower) / (upper - lower)
    )

    # VOLATILITY

    features["volatility_7d"] = returns.rolling(7).std()
    features["volatility_14d"] = returns.rolling(14).std()
    features["volatility_30d"] = returns.rolling(30).std()

    # TRUE RANGE / ATR PROXY

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            (close - previous_close).abs(),
            (close - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    features["atr_14_ratio"] = (
        true_range.rolling(14).mean() / close
    )

    # VOLUME

    features["volume_change"] = volume.pct_change(
        fill_method=None
    )

    features["volume_ma_ratio"] = (
        volume / volume.rolling(7).mean() - 1
    )

    features["volume_volatility_14d"] = (
        volume.pct_change(fill_method=None)
        .rolling(14)
        .std()
    )

    # MARKET CAP

    features["market_cap_change"] = (
        market_cap.pct_change(fill_method=None)
    )

    features["market_cap_sma_ratio"] = (
        market_cap / market_cap.rolling(14).mean() - 1
    )

    return features.replace(
        [np.inf, -np.inf],
        np.nan
    )


def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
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

        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn)
    }


def main():

    print("=" * 65)
    print("CRYPTOLAB - ENHANCED WALK-FORWARD VALIDATION")
    print("=" * 65)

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
        df["date"],
        utc=True,
        errors="coerce"
    )

    for col in required[1:]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = (
        df.dropna(subset=required)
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

    print("\nDATASET INFORMATION")
    print("Original records:", len(df))
    print("Daily records:", len(daily))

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

    print("\nMODEL DATA")
    print("Usable observations:", len(dataset))
    print("Feature count:", len(feature_columns))
    print("UP observations:", int((y == 1).sum()))
    print("DOWN observations:", int((y == 0).sum()))

    if len(dataset) < 200:
        raise ValueError("At least 200 usable observations required.")

    if y.nunique() != 2:
        raise ValueError("Both target classes are required.")

    models = {

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=5,
            random_state=RANDOM_STATE
        ),

        "Majority Baseline": DummyClassifier(
            strategy="most_frequent"        )
    }

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        gap=1
    )

    all_predictions = []
    all_metrics = []

    print("\nWALK-FORWARD VALIDATION")

    for model_name, model in models.items():

        print("\n" + "-" * 55)
        print("MODEL:", model_name)

        model_predictions = []
        fold_scores = []

        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(X),
            start=1
        ):

            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]

            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            if y_train.nunique() != 2:
                raise ValueError(
                    f"Only one training class in fold {fold}"
                )

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            fold_scores.append(
                metrics["balanced_accuracy_pct"]
            )

            print(
                f"Fold {fold}: "
                f"Training={len(train_idx)}, "
                f"Testing={len(test_idx)}, "
                f"Accuracy={metrics['accuracy_pct']:.2f}%, "
                f"Balanced Accuracy="
                f"{metrics['balanced_accuracy_pct']:.2f}%"
            )

            for i, prediction in enumerate(predictions):

                model_predictions.append({
                    "model": model_name,
                    "fold": fold,
                    "date": str(dates.iloc[test_idx[i]]),
                    "actual": int(y_test.iloc[i]),
                    "predicted": int(prediction)
                })

        prediction_df = pd.DataFrame(model_predictions)

        pooled_metrics = calculate_metrics(
            prediction_df["actual"],
            prediction_df["predicted"]
        )

        pooled_metrics["model"] = model_name

        pooled_metrics["mean_fold_balanced_accuracy_pct"] = (
            np.mean(fold_scores)
        )

        all_metrics.append(pooled_metrics)
        all_predictions.extend(model_predictions)

    comparison = pd.DataFrame(all_metrics)

    comparison = comparison.sort_values(
        "mean_fold_balanced_accuracy_pct",
        ascending=False
    ).reset_index(drop=True)

    predictions_df = pd.DataFrame(all_predictions)

    comparison.to_csv(COMPARISON_FILE, index=False)
    predictions_df.to_csv(PREDICTIONS_FILE, index=False)

    confusion_results = []

    for model_name in models:

        subset = predictions_df[
            predictions_df["model"] == model_name
        ]

        tn, fp, fn, tp = confusion_matrix(
            subset["actual"],
            subset["predicted"],
            labels=[0, 1]
        ).ravel()

        confusion_results.append({
            "model": model_name,
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        })

    pd.DataFrame(confusion_results).to_csv(
        CONFUSION_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("CRYPTOLAB ENHANCED MODEL COMPARISON")
    print("=" * 65)

    display_columns = [
        "model",
        "total_samples",
        "accuracy_pct",
        "balanced_accuracy_pct",
        "precision_pct",
        "recall_pct",
        "f1_score_pct",
        "mean_fold_balanced_accuracy_pct"
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nCONFUSION MATRICES")
    print(pd.DataFrame(confusion_results).to_string(index=False))

    winner = comparison.iloc[0]

    print("\nTOP VALIDATION CANDIDATE:")
    print(winner["model"])

    print(
        "Mean fold balanced accuracy:",
        f"{winner['mean_fold_balanced_accuracy_pct']:.2f}%"
    )

    print("\nFILES SAVED:")
    print(COMPARISON_FILE)
    print(PREDICTIONS_FILE)
    print(CONFUSION_FILE)

    print("\nEnhanced validation completed successfully.")

    print(
        "\nIMPORTANT: These are model-selection results, "
        "not independent final performance estimates."
    )


if __name__ == "__main__":
    main()
