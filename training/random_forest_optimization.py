
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import balanced_accuracy_score


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "eth_prices.csv"

FEATURE_FILE = BASE_DIR / "training" / "advanced_model_validation.py"

OUTPUT_FILE = BASE_DIR / "data" / "random_forest_optimization.csv"

RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 30


def main():

    print("=" * 65)
    print("CRYPTOLAB - RANDOM FOREST OPTIMIZATION")
    print("=" * 65)

    # Reuse the existing feature engineering function.
    import sys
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

    dataset = (
        dataset.replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )

    X = dataset[features.columns]
    y = dataset["target"].astype(int)

    print("Usable observations:", len(X))
    print("Features:", len(X.columns))

    configurations = []

    for depth in [3, 4, 5, 6, None]:

        for leaf in [3, 5, 8]:

            for trees in [100, 300]:

                configurations.append({
                    "max_depth": depth,
                    "min_samples_leaf": leaf,
                    "n_estimators": trees
                })

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        gap=1
    )

    results = []

    print("\nTesting configurations:", len(configurations))

    for number, config in enumerate(configurations, start=1):

        fold_scores = []

        for train_idx, test_idx in splitter.split(X):

            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]

            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            model = RandomForestClassifier(
                n_estimators=config["n_estimators"],
                max_depth=config["max_depth"],
                min_samples_leaf=config["min_samples_leaf"],
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            score = balanced_accuracy_score(
                y_test,
                predictions
            ) * 100

            fold_scores.append(score)

        results.append({
            **config,
            "mean_balanced_accuracy_pct": np.mean(fold_scores),
            "std_balanced_accuracy_pct": np.std(fold_scores),
            "fold_1": fold_scores[0],
            "fold_2": fold_scores[1],
            "fold_3": fold_scores[2],
            "fold_4": fold_scores[3],
            "fold_5": fold_scores[4]
        })

        print(
            f"{number}/{len(configurations)} "
            f"Depth={config['max_depth']} "
            f"Leaf={config['min_samples_leaf']} "
            f"Trees={config['n_estimators']} "
            f"Score={np.mean(fold_scores):.2f}%"
        )

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        ["mean_balanced_accuracy_pct", "std_balanced_accuracy_pct"],
        ascending=[False, True]
    ).reset_index(drop=True)

    comparison.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("TOP 10 RANDOM FOREST CONFIGURATIONS")
    print("=" * 65)

    print(
        comparison.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nBEST CONFIGURATION:")
    print(comparison.iloc[0].to_dict())

    print("\nSaved:", OUTPUT_FILE)

    print("\nOptimization completed.")


if __name__ == "__main__":
    main()
