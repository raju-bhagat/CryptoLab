
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CRYPTOLAB V4.8 - REDUNDANCY REDUCTION & MODEL COMPARISON
# ============================================================

DATA_PATH = Path("data/eth_features_4y.csv")
OUTPUT_DIR = Path("data")

CORRELATION_THRESHOLD = 0.90
N_SPLITS = 5
GAP = 1

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"], utc=True)
df = df.sort_values("date").reset_index(drop=True)

excluded = [
    "date",
    "target_date",
    "close_usd",
    "next_close_usd",
    "target"
]

feature_columns = [
    c for c in df.columns if c not in excluded
]

X = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

X = X.replace([np.inf, -np.inf], np.nan)

y = pd.to_numeric(df["target"], errors="coerce")

valid = X.notna().all(axis=1) & y.notna()

X = X.loc[valid].reset_index(drop=True)
y = y.loc[valid].astype(int).reset_index(drop=True)

if len(X) <= N_SPLITS + GAP:
    raise ValueError("Insufficient data for validation.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")


# ============================================================
# MODEL FACTORY
# ============================================================

def create_models():

    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.1,
                max_iter=3000,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=4,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        )
    }


# ============================================================
# TRAINING-ONLY CORRELATION REDUCTION
# ============================================================

def reduce_features(X_train, threshold=0.90):

    correlation = X_train.corr().abs()

    kept = []
    dropped = []

    for feature in X_train.columns:

        correlated_feature = None
        highest_corr = 0.0

        for previous in kept:

            value = correlation.loc[feature, previous]

            if pd.notna(value) and value >= threshold:

                if value > highest_corr:
                    highest_corr = value
                    correlated_feature = previous

        if correlated_feature is None:

            kept.append(feature)

        else:

            dropped.append({
                "feature": feature,
                "correlated_with": correlated_feature,
                "correlation": highest_corr
            })

    return kept, dropped


# ============================================================
# WALK-FORWARD VALIDATION
# ============================================================

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS,
    gap=GAP
)

results = []
selection_results = []

print("=" * 70)
print("CRYPTOLAB V4.8 - REDUNDANCY REDUCTION")
print("=" * 70)

print("Dataset rows:", len(X))
print("Original features:", len(feature_columns))
print("Validation folds:", N_SPLITS)
print("Validation gap:", GAP)
print("Correlation threshold:", CORRELATION_THRESHOLD)


for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Select features using training data only
    reduced_features, dropped_features = reduce_features(
        X_train,
        CORRELATION_THRESHOLD
    )

    X_train_reduced = X_train[reduced_features]
    X_test_reduced = X_test[reduced_features]

    print("\n" + "=" * 55)
    print(f"FOLD {fold}")
    print("=" * 55)

    print("Training rows:", len(train_idx))
    print("Validation rows:", len(test_idx))
    print("Original features:", len(feature_columns))
    print("Reduced features:", len(reduced_features))
    print("Removed features:", len(dropped_features))

    # Save feature selection decisions
    for feature in feature_columns:

        dropped_info = next(
            (
                item for item in dropped_features
                if item["feature"] == feature
            ),
            None
        )

        selection_results.append({
            "fold": fold,
            "feature": feature,
            "status": (
                "DROPPED"
                if dropped_info else "KEPT"
            ),
            "correlated_with": (
                dropped_info["correlated_with"]
                if dropped_info else None
            ),
            "correlation": (
                dropped_info["correlation"]
                if dropped_info else None
            )
        })

    # Dummy baseline
    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    dummy.fit(X_train, y_train)

    dummy_predictions = dummy.predict(X_test)

    dummy_accuracy = accuracy_score(
        y_test, dummy_predictions
    )

    dummy_balanced = balanced_accuracy_score(
        y_test, dummy_predictions
    )

    results.append({
        "fold": fold,
        "model": "Dummy Baseline",
        "feature_set": "None",
        "feature_count": 0,
        "accuracy_pct": dummy_accuracy * 100,
        "balanced_accuracy_pct": dummy_balanced * 100,
        "roc_auc_pct": 50.0
    })

    print(
        f"Dummy Baseline: "
        f"Accuracy={dummy_accuracy * 100:.2f}%"
    )

    # Compare full and reduced feature sets
    feature_sets = {
        "Full": (X_train, X_test),
        "Reduced": (
            X_train_reduced,
            X_test_reduced
        )
    }

    for feature_set_name, (
        train_data, test_data
    ) in feature_sets.items():

        models = create_models()

        for model_name, model in models.items():

            model.fit(train_data, y_train)

            predictions = model.predict(test_data)

            probabilities = model.predict_proba(
                test_data
            )[:, 1]

            accuracy = accuracy_score(
                y_test, predictions
            )

            balanced = balanced_accuracy_score(
                y_test, predictions
            )

            auc = (
                roc_auc_score(y_test, probabilities)
                if y_test.nunique() == 2
                else np.nan
            )

            results.append({
                "fold": fold,
                "model": model_name,
                "feature_set": feature_set_name,
                "feature_count": len(train_data.columns),
                "accuracy_pct": accuracy * 100,
                "balanced_accuracy_pct": balanced * 100,
                "roc_auc_pct": (
                    auc * 100 if not np.isnan(auc)
                    else None
                )
            })

            print(
                f"{model_name} ({feature_set_name}): "
                f"Accuracy={accuracy * 100:.2f}% | "
                f"Balanced={balanced * 100:.2f}% | "
                f"ROC-AUC={auc * 100:.2f}%"
            )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df[
    ["accuracy_pct", "balanced_accuracy_pct", "roc_auc_pct"]
] = results_df[
    ["accuracy_pct", "balanced_accuracy_pct", "roc_auc_pct"]
].round(2)

summary = (
    results_df.groupby(
        ["model", "feature_set"]
    )
    .agg(
        mean_accuracy_pct=("accuracy_pct", "mean"),
        mean_balanced_accuracy_pct=(
            "balanced_accuracy_pct", "mean"
        ),
        mean_roc_auc_pct=("roc_auc_pct", "mean"),
        std_balanced_accuracy_pct=(
            "balanced_accuracy_pct", "std"
        )
    )
    .reset_index()
    .round(2)
)

selection_df = pd.DataFrame(selection_results)

results_df.to_csv(
    OUTPUT_DIR / "walk_forward_v48_fold_results.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "walk_forward_v48_summary.csv",
    index=False
)

selection_df.to_csv(
    OUTPUT_DIR / "v48_feature_selection.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("CRYPTOLAB V4.8 - FINAL SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nFEATURE SELECTION SUMMARY:")

print(
    selection_df.groupby(
        ["fold", "status"]
    ).size().unstack(fill_value=0).to_string()
)

print("\nSAVED FILES:")
print("data/walk_forward_v48_fold_results.csv")
print("data/walk_forward_v48_summary.csv")
print("data/v48_feature_selection.csv")

print("\nCRYPTOLAB V4.8 COMPLETE")
