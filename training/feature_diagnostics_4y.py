
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

INPUT = Path("data/eth_features_4y.csv")
OUTPUT_DIR = Path("data")

df = pd.read_csv(INPUT)

FEATURES = [
    c for c in df.columns
    if c not in [
        "date",
        "target_date",
        "close_usd",
        "next_close_usd",
        "target"
    ]
]

X = df[FEATURES].replace(
    [np.inf, -np.inf], np.nan
)

y = df["target"]

if X.isna().any().any():
    raise ValueError("Missing feature values detected.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

# 1. Correlation analysis
corr = X.corr()

corr.to_csv(
    OUTPUT_DIR / "feature_correlation_4y.csv"
)

pairs = []

for i in range(len(FEATURES)):
    for j in range(i + 1, len(FEATURES)):
        value = corr.iloc[i, j]

        if abs(value) >= 0.90:
            pairs.append({
                "feature_1": FEATURES[i],
                "feature_2": FEATURES[j],
                "correlation": value
            })

pd.DataFrame(pairs).to_csv(
    OUTPUT_DIR / "high_correlation_features.csv",
    index=False
)

# 2. Chronological diagnostic folds
n = len(df)
fold_size = n // 6

rf_importances = []
lr_coefficients = []

for fold in range(1, 6):

    train_end = fold * fold_size
    val_end = min(train_end + fold_size, n)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    if len(X_train) < 100 or y_train.nunique() < 2:
        continue

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    rf_importances.append(
        pd.Series(
            rf.feature_importances_,
            index=FEATURES,
            name=f"fold_{fold}"
        )
    )

    # Logistic Regression
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ])

    lr.fit(X_train, y_train)

    lr_coefficients.append(
        pd.Series(
            lr.named_steps["model"].coef_[0],
            index=FEATURES,
            name=f"fold_{fold}"
        )
    )

# 3. Aggregate importance
rf_df = pd.concat(rf_importances, axis=1)
lr_df = pd.concat(lr_coefficients, axis=1)

rf_summary = pd.DataFrame({
    "mean_importance": rf_df.mean(axis=1),
    "std_importance": rf_df.std(axis=1)
}).sort_values(
    "mean_importance",
    ascending=False
)

lr_summary = pd.DataFrame({
    "mean_coefficient": lr_df.mean(axis=1),
    "std_coefficient": lr_df.std(axis=1)
})

rf_summary.to_csv(
    OUTPUT_DIR / "rf_feature_importance_4y.csv"
)

lr_summary.to_csv(
    OUTPUT_DIR / "lr_feature_coefficients_4y.csv"
)

# 4. Report
print("=" * 60)
print("CRYPTOLAB V4.7 - FEATURE DIAGNOSTICS")
print("=" * 60)

print("Dataset rows:", len(df))
print("Features:", len(FEATURES))
print("Diagnostic folds:", len(rf_importances))

print("\nTOP 15 RANDOM FOREST FEATURES:")
print(rf_summary.head(15).to_string())

print("\nTOP 15 LOGISTIC REGRESSION COEFFICIENTS:")
print(
    lr_summary.assign(
        abs_coefficient=lr_summary["mean_coefficient"].abs()
    ).sort_values(
        "abs_coefficient",
        ascending=False
    ).head(15).to_string()
)

print("\nHIGHLY CORRELATED FEATURE PAIRS:")
print(pd.DataFrame(pairs).to_string(index=False))

print("\nSAVED FILES:")
print("data/feature_correlation_4y.csv")
print("data/high_correlation_features.csv")
print("data/rf_feature_importance_4y.csv")
print("data/lr_feature_coefficients_4y.csv")

print("\nCRYPTOLAB V4.7 COMPLETE")
