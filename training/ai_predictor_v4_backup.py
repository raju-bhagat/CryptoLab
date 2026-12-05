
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
    confusion_matrix,
    classification_report
)

# ==========================================
# CRYPTOLAB AI PREDICTION ENGINE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "eth_prices.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "eth_direction_model.pkl"
PREDICTION_FILE = OUTPUT_DIR / "ai_prediction.csv"
TEST_FILE = OUTPUT_DIR / "ai_test_predictions.csv"

RANDOM_STATE = 42

print("=" * 55)
print("CRYPTOLAB AI MARKET PREDICTION ENGINE")
print("=" * 55)


# ==========================================
# 1. LOAD HISTORICAL DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"], utc=True)

df = df.sort_values("date").drop_duplicates(
    subset="date"
).reset_index(drop=True)

required_columns = [
    "date",
    "price_usd",
    "volume_usd",
    "market_cap_usd"
]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Required ETH data columns are missing.")

for column in required_columns[1:]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_columns).reset_index(drop=True)

if len(df) < 100:
    raise ValueError("At least 100 historical records are required.")

print(f"\nHistorical records: {len(df)}")


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

close = df["price_usd"]
volume = df["volume_usd"]
market_cap = df["market_cap_usd"]

features = pd.DataFrame(index=df.index)

# Price returns
features["return_1d"] = close.pct_change(fill_method=None)
features["return_3d"] = close.pct_change(3, fill_method=None)
features["return_7d"] = close.pct_change(7, fill_method=None)

# Moving averages
features["sma_7_ratio"] = close / close.rolling(7).mean() - 1
features["sma_14_ratio"] = close / close.rolling(14).mean() - 1
features["sma_30_ratio"] = close / close.rolling(30).mean() - 1

# Exponential moving averages
ema_12 = close.ewm(span=12, adjust=False).mean()
ema_26 = close.ewm(span=26, adjust=False).mean()

features["ema_12_ratio"] = close / ema_12 - 1
features["ema_26_ratio"] = close / ema_26 - 1

# RSI
delta = close.diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1/14,
    adjust=False,
    min_periods=14
).mean()

avg_loss = loss.ewm(
    alpha=1/14,
    adjust=False,
    min_periods=14
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)

features["rsi_14"] = (
    100 - (100 / (1 + rs))
).where(avg_loss != 0, np.where(avg_gain != 0, 100, 50))

# MACD
macd = ema_12 - ema_26

signal = macd.ewm(
    span=9,
    adjust=False
).mean()

features["macd_ratio"] = macd / close
features["macd_signal_ratio"] = signal / close
features["macd_hist_ratio"] = (macd - signal) / close

# Volatility
features["volatility_7d"] = (
    features["return_1d"].rolling(7).std()
)

features["volatility_14d"] = (
    features["return_1d"].rolling(14).std()
)

# Volume and market capitalization
features["volume_change"] = volume.pct_change(fill_method=None)
features["volume_ma_ratio"] = (
    volume / volume.rolling(7).mean() - 1
)

features["market_cap_change"] = market_cap.pct_change(
    fill_method=None
)

features = features.replace([np.inf, -np.inf], np.nan)


# ==========================================
# 3. CREATE NEXT-DAY TARGET
# ==========================================

next_close = close.shift(-1)

target = (
    (next_close > close)
    .where(next_close.notna())
    .astype("float")
)

dataset = features.copy()

dataset["target"] = target

valid_index = dataset.dropna().index

dataset_dates = df.loc[
    valid_index, "date"
].reset_index(drop=True)

dataset = dataset.loc[
    valid_index
].reset_index(drop=True)

X = dataset[features.columns]
y = dataset["target"].astype(int)

print(f"Usable training records: {len(dataset)}")
print(f"Features: {len(features.columns)}")

if len(dataset) < 80:
    raise ValueError("Not enough usable observations.")


# ==========================================
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

split_index = int(len(dataset) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

if y_train.nunique() < 2:
    raise ValueError("Training data must contain both classes.")

print(f"\nTraining records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")


# ==========================================
# 5. TRAIN RANDOM FOREST
# ==========================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining AI model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test, test_predictions
)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

baseline_prediction = np.full(
    len(y_test),
    y_train.mode().iloc[0]
)

baseline_accuracy = accuracy_score(
    y_test, baseline_prediction
)

print("\n" + "=" * 55)
print("MODEL PERFORMANCE")
print("=" * 55)

print(f"Accuracy:          {accuracy:.2%}")
print(f"Balanced accuracy: {balanced_accuracy:.2%}")
print(f"Precision:         {precision:.2%}")
print(f"Recall:            {recall:.2%}")
print(f"F1 score:          {f1:.3f}")
print(f"Baseline accuracy: {baseline_accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["DOWN", "UP"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
))


# ==========================================
# 7. SAVE TEST PREDICTIONS
# ==========================================

test_results = pd.DataFrame({
    "actual_direction": y_test.map({
        0: "DOWN",
        1: "UP"
    }).values,

    "predicted_direction": pd.Series(
        test_predictions,
        index=y_test.index
    ).map({
        0: "DOWN",
        1: "UP"
    }).values
})

test_results["date"] = dataset_dates.iloc[
    split_index:
].values

test_results.to_csv(TEST_FILE, index=False)


# ==========================================
# 8. TRAIN FINAL MODEL
# ==========================================

final_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

final_model.fit(X, y)

joblib.dump(
    {
        "model": final_model,
        "features": list(X.columns),
        "training_records": len(X),
        "last_training_date": str(df["date"].iloc[-2])
    },
    MODEL_FILE
)

print("\nFinal model saved:", MODEL_FILE)


# ==========================================
# 9. PREDICT NEXT-DAY DIRECTION
# ==========================================

latest_features = features.iloc[[-1]]

if latest_features.isna().any().any():
    raise ValueError("Latest observation has missing indicators.")

latest_prediction = final_model.predict(
    latest_features
)[0]

probabilities = final_model.predict_proba(
    latest_features
)[0]

class_probabilities = dict(
    zip(final_model.classes_, probabilities)
)

up_probability = class_probabilities.get(1, 0) * 100
down_probability = class_probabilities.get(0, 0) * 100

latest_price = close.iloc[-1]
latest_date = df["date"].iloc[-1]

direction = "UP" if latest_prediction == 1 else "DOWN"

print("\n" + "=" * 55)
print("NEXT-DAY ETH DIRECTION ESTIMATE")
print("=" * 55)

print(f"Latest data date: {latest_date}")
print(f"Latest ETH price: ${latest_price:,.2f}")
print(f"Predicted direction: {direction}")
print(f"UP probability: {up_probability:.2f}%")
print(f"DOWN probability: {down_probability:.2f}%")

prediction_output = pd.DataFrame([{
    "data_date": latest_date,
    "latest_price_usd": latest_price,
    "predicted_direction": direction,
    "up_probability_pct": up_probability,
    "down_probability_pct": down_probability,
    "model": "Random Forest"
}])

prediction_output.to_csv(
    PREDICTION_FILE,
    index=False
)

print("\nPrediction saved:", PREDICTION_FILE)

print("\nCryptoLab AI Engine completed successfully!")
