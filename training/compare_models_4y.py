import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import make_scorer, balanced_accuracy_score

df = pd.read_csv("data/eth_features_4y.csv")

excluded = [
    "date", "target_date", "close_usd",
    "next_close_usd", "target"
]

X = df.drop(columns=excluded)
y = df["target"].astype(int)

# Preserve the original chronological test boundary
split = int(len(df) * 0.85)

X_train = X.iloc[:split]
y_train = y.iloc[:split]

models = {
    "Dummy Baseline": DummyClassifier(strategy="prior"),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            max_iter=2000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=4,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )
}

cv = TimeSeriesSplit(n_splits=5)

results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "roc_auc": "roc_auc"
        },
        n_jobs=-1
    )

    results.append({
        "model": name,
        "accuracy_pct": round(
            scores["test_accuracy"].mean() * 100, 2
        ),
        "balanced_accuracy_pct": round(
            scores["test_balanced_accuracy"].mean() * 100, 2
        ),
        "roc_auc_pct": round(
            scores["test_roc_auc"].mean() * 100, 2
        )
    })

result_df = pd.DataFrame(results)

result_df.to_csv(
    "data/model_comparison_4y.csv",
    index=False
)

print("=" * 60)
print("CRYPTOLAB V4.4 - MODEL COMPARISON")
print("=" * 60)

print(result_df.to_string(index=False))

print("\nSaved: data/model_comparison_4y.csv")
