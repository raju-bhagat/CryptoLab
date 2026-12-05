import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/eth_features_4y.csv")
OUTPUT_DIR = Path("data")

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

excluded = [
    "date",
    "target_date",
    "close_usd",
    "next_close_usd",
    "target",
]

feature_columns = [c for c in df.columns if c not in excluded]

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(df["target"], errors="coerce")

valid = X.notna().all(axis=1) & y.notna()
X = X.loc[valid].reset_index(drop=True)
y = y.loc[valid].astype(int).reset_index(drop=True)

models = {
    "Dummy Baseline": DummyClassifier(strategy="most_frequent"),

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

splitter = TimeSeriesSplit(n_splits=5, gap=1)

results = []

print("=" * 65)
print("CRYPTOLAB V4.6 - WALK-FORWARD VALIDATION")
print("=" * 65)

print(f"Total usable rows: {len(X)}")
print(f"Features: {len(feature_columns)}")
print("Validation folds: 5")
print("Gap between training and validation: 1 row")

for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"\nFOLD {fold}")
    print(f"Training rows: {len(train_idx)}")
    print(f"Validation rows: {len(test_idx)}")

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        balanced = balanced_accuracy_score(y_test, predictions)

        auc = (
            roc_auc_score(y_test, probabilities)
            if probabilities is not None and y_test.nunique() == 2
            else np.nan
        )

        results.append({
            "fold": fold,
            "model": name,
            "train_rows": len(train_idx),
            "validation_rows": len(test_idx),
            "accuracy_pct": round(accuracy * 100, 2),
            "balanced_accuracy_pct": round(balanced * 100, 2),
            "roc_auc_pct": round(auc * 100, 2)
                if not np.isnan(auc) else None
        })

        print(
            f"{name}: "
            f"Accuracy={accuracy * 100:.2f}% | "
            f"Balanced={balanced * 100:.2f}% | "
            f"ROC-AUC={auc * 100:.2f}%"
        )

results_df = pd.DataFrame(results)

summary = (
    results_df.groupby("model")
    .agg(
        mean_accuracy_pct=("accuracy_pct", "mean"),
        mean_balanced_accuracy_pct=("balanced_accuracy_pct", "mean"),
        mean_roc_auc_pct=("roc_auc_pct", "mean"),
        std_balanced_accuracy_pct=("balanced_accuracy_pct", "std")
    )
    .reset_index()
)

summary = summary.round(2)

results_df.to_csv(
    OUTPUT_DIR / "walk_forward_fold_results.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "walk_forward_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("WALK-FORWARD SUMMARY")
print("=" * 65)
print(summary.to_string(index=False))

print("\nSaved:")
print("data/walk_forward_fold_results.csv")
print("data/walk_forward_summary.csv")

print("\nCRYPTOLAB V4.6 COMPLETE")
