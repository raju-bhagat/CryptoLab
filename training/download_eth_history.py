import yfinance as yf
import pandas as pd
from pathlib import Path

START_DATE = "2022-12-04"
END_DATE = "2026-12-04"

OUTPUT = Path("data/eth_prices_4y.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("CRYPTOLAB - 4 YEAR ETH HISTORICAL DATA DOWNLOAD")
print("=" * 55)

df = yf.Ticker("ETH-USD").history(
    start=START_DATE,
    end=END_DATE,
    interval="1d",
    auto_adjust=False,
    repair=True
)

if df.empty:
    raise RuntimeError("No ETH data received. Check your internet connection.")

df = df.reset_index()

df.columns = [
    str(c).lower().replace(" ", "_")
    for c in df.columns
]

df = df.rename(columns={
    "date": "date",
    "datetime": "date",
    "open": "open_usd",
    "high": "high_usd",
    "low": "low_usd",
    "close": "price_usd",
    "volume": "volume_usd"
})

required = [
    "date", "open_usd", "high_usd",
    "low_usd", "price_usd", "volume_usd"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required].copy()

df["date"] = pd.to_datetime(
    df["date"], utc=True
).dt.strftime("%Y-%m-%d")

for col in required[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required)
df = df.drop_duplicates(subset="date")
df = df.sort_values("date").reset_index(drop=True)

if len(df) < 1000:
    raise RuntimeError(
        f"Unexpectedly low row count: {len(df)}"
    )

df.to_csv(OUTPUT, index=False)

print("\nDOWNLOAD SUCCESSFUL")
print("Rows:", len(df))
print("Start:", df["date"].min())
print("End:", df["date"].max())
print("Columns:", df.columns.tolist())
print("\nLatest 5 records:")
print(df.tail().to_string(index=False))
print("\nSaved to:", OUTPUT)
