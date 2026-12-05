import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.inspection import permutation_importance

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA = Path("data/eth_features_4y.csv")
OUTPUT = Path("data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("CRYPTOLAB V4.3 - CHRONOLOGICAL RANDOM FOREST VALIDATION")
print("=" * 65)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA)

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

X = df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

y = df["target"].astype(int)

if X.isna().any().any():
    raise ValueError("Missing feature values detected.")

if len(X) < 500:
    raise ValueError("Insufficient training observations.")

# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.85)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

test_dates = df["date"].iloc[split_index:]

print("\nDATASET INFORMATION")
print("Total rows:", len(df))
print("Features:", len(feature_columns))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print(
    "Training period:",
    df["date"].iloc[0],
    "to",
    df["date"].iloc[split_index - 1]
)

print(
    "Testing period:",
    test_dates.iloc[0],
    "to",
    test_dates.iloc[-1]
)

# --------------------------------------------------
# RANDOM FOREST HYPERPARAMETER SEARCH
# --------------------------------------------------

print("\nSTARTING CHRONOLOGICAL HYPERPARAMETER SEARCH...")

model = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

parameters = {
    "n_estimators": [200, 400],
    "max_depth": [4, 8, None],
    "min_samples_leaf": [5, 10],
    "max_features": ["sqrt"]
}

cv = TimeSeriesSplit(n_splits=5)

search = GridSearchCV(
    estimator=model,
    param_grid=parameters,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBEST PARAMETERS:")
print(search.best_params_)

print(
    "Best chronological CV balanced accuracy:",
    round(search.best_score_ * 100, 2), "%"
)

# --------------------------------------------------
# FINAL UNTOUCHED TEST
# --------------------------------------------------

predictions = best_model.predict(X_test)

probabilities = best_model.predict_proba(X_test)[:, 1]

majority_class = int(y_train.mode().iloc[0])

baseline_predictions = np.full(
    len(y_test), majority_class
)

results = {
    "model": "Optimized Random Forest",
    "test_rows": int(len(y_test)),
    "accuracy_pct": round(
        accuracy_score(y_test, predictions) * 100, 2
    ),
    "balanced_accuracy_pct": round(
        balanced_accuracy_score(y_test, predictions) * 100, 2
    ),
    "precision_up_pct": round(
        precision_score(y_test, predictions, zero_division=0) * 100, 2
    ),
    "recall_up_pct": round(
        recall_score(y_test, predictions, zero_division=0) * 100, 2
    ),
    "f1_up_pct": round(
        f1_score(y_test, predictions, zero_division=0) * 100, 2
    ),
    "roc_auc_pct": round(
        roc_auc_score(y_test, probabilities) * 100, 2
    ),
    "majority_baseline_pct": round(
        accuracy_score(y_test, baseline_predictions) * 100, 2
    )
}

print("\n" + "=" * 65)
print("FINAL OUT-OF-SAMPLE RESULTS")
print("=" * 65)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["DOWN", "UP"],
        zero_division=0
    )
)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

prediction_output = pd.DataFrame({
    "date": test_dates.dt.strftime("%Y-%m-%d"),
    "actual": y_test.to_numpy(),
    "predicted": predictions,
    "up_probability_pct": probabilities * 100
})

prediction_output["predicted_direction"] = np.where(
    predictions == 1, "UP", "DOWN"
)

prediction_output["actual_direction"] = np.where(
    y_test.to_numpy() == 1, "UP", "DOWN"
)

prediction_output.to_csv(
    OUTPUT / "rf_4y_predictions.csv",
    index=False
)

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

print("\nCALCULATING FEATURE IMPORTANCE...")

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="balanced_accuracy",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
)

importance_df.to_csv(
    OUTPUT / "rf_4y_feature_importance.csv",
    index=False
)

print("\nTOP 10 FEATURES")
print(importance_df.head(10).to_string(index=False))

# --------------------------------------------------
# SAVE MODEL AND METRICS
# --------------------------------------------------

joblib.dump(
    {
        "model": best_model,
        "features": feature_columns,
        "best_parameters": search.best_params_
    },
    MODEL_DIR / "rf_4y_model.pkl"
)

with open(
    OUTPUT / "rf_4y_metrics.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 65)
print("CRYPTOLAB V4.3 COMPLETE")
print("=" * 65)

print("Saved:")
print("data/rf_4y_predictions.csv")
print("data/rf_4y_feature_importance.csv")
print("data/rf_4y_metrics.json")
print("models/rf_4y_model.pkl")
