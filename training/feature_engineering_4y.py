import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/eth_prices_4y.csv")
OUTPUT = Path("data/eth_features_4y.csv")

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"], utc=True)

df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

close = df["price_usd"]
open_price = df["open_usd"]
high = df["high_usd"]
low = df["low_usd"]
volume = df["volume_usd"]

features = pd.DataFrame(index=df.index)

# 1-6: Price and candle features
features["daily_return"] = close.pct_change()
features["log_return"] = np.log(close / close.shift(1))
features["intraday_range_pct"] = (high - low) / close
features["candle_body_pct"] = (close - open_price) / open_price
features["upper_wick_pct"] = (high - df[["open_usd", "price_usd"]].max(axis=1)) / close
features["lower_wick_pct"] = (df[["open_usd", "price_usd"]].min(axis=1) - low) / close

# 7-8: Volume features
features["volume_change"] = volume.pct_change()
volume_sma = volume.rolling(20).mean()
features["volume_sma_ratio"] = volume / volume_sma - 1

# 9-13: Moving averages
for period in [5, 10, 20, 50]:
    sma = close.rolling(period).mean()
    features[f"sma_{period}_ratio"] = close / sma - 1

ema12 = close.ewm(span=12, adjust=False).mean()
ema26 = close.ewm(span=26, adjust=False).mean()

features["ema_12_ratio"] = close / ema12 - 1
features["ema_26_ratio"] = close / ema26 - 1

# 14: MACD
features["macd_pct"] = (ema12 - ema26) / close

# 15: RSI
delta = close.diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1/14, adjust=False, min_periods=14
).mean()

avg_loss = loss.ewm(
    alpha=1/14, adjust=False, min_periods=14
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)

rsi = 100 - (100 / (1 + rs))

rsi = rsi.mask(
    (avg_loss == 0) & (avg_gain > 0),
    100
)

rsi = rsi.mask(
    (avg_loss == 0) & (avg_gain == 0),
    50
)

features["rsi_14"] = rsi
# 16-17: Historical volatility
features["volatility_10"] = features["daily_return"].rolling(10).std()
features["volatility_20"] = features["daily_return"].rolling(20).std()

# 18-19: Bollinger Bands
bb_middle = close.rolling(20).mean()
bb_std = close.rolling(20).std()

bb_upper = bb_middle + 2 * bb_std
bb_lower = bb_middle - 2 * bb_std

features["bb_width_pct"] = (bb_upper - bb_lower) / bb_middle
features["bb_position"] = (
    (close - bb_lower) / (bb_upper - bb_lower)
)

# 20-21: Momentum
features["roc_10"] = close / close.shift(10) - 1
features["roc_20"] = close / close.shift(20) - 1

# 22: ATR normalized by closing price
previous_close = close.shift(1)

true_range = pd.concat([
    high - low,
    (high - previous_close).abs(),
    (low - previous_close).abs()
], axis=1).max(axis=1)

features["atr_14_pct"] = (
    true_range.rolling(14).mean() / close
)

# Next-calendar-day direction target
next_close = close.shift(-1)

target = (next_close > close).astype("float")
target[next_close.isna()] = np.nan

result = pd.DataFrame({
    "date": df["date"],
    "target_date": df["date"].shift(-1),
    "close_usd": close,
    "next_close_usd": next_close,
    "target": target
})

result = pd.concat([result, features], axis=1)

# Remove incomplete rolling features and final row
result = result.replace([np.inf, -np.inf], np.nan)
result = result.dropna().reset_index(drop=True)

result["target"] = result["target"].astype(int)

result.to_csv(OUTPUT, index=False)

print("=" * 55)
print("CRYPTOLAB V4.2 - FOUR YEAR FEATURE ENGINEERING")
print("=" * 55)
print("Raw rows:", len(df))
print("Feature count:", len(features.columns))
print("Usable rows:", len(result))
print("UP targets:", (result["target"] == 1).sum())
print("DOWN targets:", (result["target"] == 0).sum())
print("Missing values:", result.isna().sum().sum())
print("Output:", OUTPUT)

print("\nLATEST 5 RECORDS:")
print(result.tail().to_string(index=False))

print("\nFEATURE COLUMNS:")
print(features.columns.tolist())
