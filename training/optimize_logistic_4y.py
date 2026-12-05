import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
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

DATA = Path("data/eth_features_4y.csv")

print("=" * 65)
print("CRYPTOLAB V4.5 - LOGISTIC REGRESSION OPTIMIZATION")
print("=" * 65)

df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"], utc=True)
df = df.sort_values("date").reset_index(drop=True)

excluded = [
    "date", "target_date", "close_usd",
    "next_close_usd", "target"
]

features = [c for c in df.columns if c not in excluded]

X = df[features]
y = df["target"].astype(int)

# Chronological 85/15 split
split = int(len(df) * 0.85)

X_train = X.iloc[:split]
y_train = y.iloc[:split]

X_test = X.iloc[split:]
y_test = y.iloc[split:]

test_dates = df["date"].iloc[split:]

print("\nTRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))
print("FEATURES:", len(features))

# Pipeline prevents scaling leakage
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

# One-day gap because each label uses next day's close
cv = TimeSeriesSplit(
    n_splits=5,
    gap=1
)

parameters = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}

print("\nOPTIMIZING LOGISTIC REGRESSION...")

search = GridSearchCV(
    pipeline,
    parameters,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBEST PARAMETERS:")
print(search.best_params_)

print(
    "CV balanced accuracy:",
    round(search.best_score_ * 100, 2), "%"
)

# Final chronological evaluation
predictions = best_model.predict(X_test)

probabilities = best_model.predict_proba(X_test)[:, 1]

# Majority-class training baseline
majority = int(y_train.mode().iloc[0])

baseline = np.full(len(y_test), majority)

metrics = {
    "model": "Optimized Logistic Regression",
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
        accuracy_score(y_test, baseline) * 100, 2
    )
}

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["DOWN", "UP"],
    zero_division=0
))

# Save predictions
output = pd.DataFrame({
    "date": test_dates.dt.strftime("%Y-%m-%d"),
    "actual": y_test.to_numpy(),
    "predicted": predictions,
    "up_probability_pct": probabilities * 100
})

output["predicted_direction"] = np.where(
    predictions == 1, "UP", "DOWN"
)

output["actual_direction"] = np.where(
    y_test.to_numpy() == 1, "UP", "DOWN"
)

output.to_csv(
    "data/logistic_4y_predictions.csv",
    index=False
)

# Save metrics
with open("data/logistic_4y_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Save model
joblib.dump({
    "model": best_model,
    "features": features,
    "parameters": search.best_params_
}, "models/logistic_4y_model.pkl")

print("\nSAVED FILES:")
print("data/logistic_4y_predictions.csv")
print("data/logistic_4y_metrics.json")
print("models/logistic_4y_model.pkl")

print("\nCRYPTOLAB V4.5 COMPLETE")
