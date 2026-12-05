
import pandas as pd
from pathlib import Path

# CryptoLab directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "eth_prices.csv"
OUTPUT_FILE = BASE_DIR / "data" / "eth_analysis.csv"


def calculate_rsi(prices, period=14):
    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    # Handle periods with no losses or no gains
    rsi = rsi.mask(avg_loss == 0, 100)
    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50
    )

    return rsi


def analyze_eth():

    print("CryptoLab ETH Analyzer Started")

    if not INPUT_FILE.exists():
        print("Error: ETH price dataset not found.")
        return

    df = pd.read_csv(INPUT_FILE)

    # Validate data
    required = [
        "date",
        "price_usd",
        "volume_usd",
        "market_cap_usd"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        print("Missing columns:", missing)
        return

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    for column in required[1:]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=["date", "price_usd"])

    df = df.sort_values("date")

    df = df.drop_duplicates(
        subset=["date"],
        keep="last"
    )

    df = df.reset_index(drop=True)

    # Daily return
    df["daily_return_pct"] = (
        df["price_usd"].pct_change() * 100
    )

    # Simple moving averages
    df["sma_20"] = (
        df["price_usd"].rolling(20).mean()
    )

    df["sma_50"] = (
        df["price_usd"].rolling(50).mean()
    )

    # Relative Strength Index
    df["rsi_14"] = calculate_rsi(
        df["price_usd"],
        14
    )

    # MACD
    ema_12 = df["price_usd"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = df["price_usd"].ewm(
        span=26,
        adjust=False
    ).mean()

    df["macd"] = ema_12 - ema_26

    df["macd_signal"] = df["macd"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["macd_histogram"] = (
        df["macd"] - df["macd_signal"]
    )

    # Rolling volatility
    df["volatility_20"] = (
        df["daily_return_pct"]
        .rolling(20)
        .std()
    )

    # Save results
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nETH analysis completed!")
    print("Total observations:", len(df))
    print("Saved to:", OUTPUT_FILE)

    print("\nLatest analysis:")
    print(
        df[
            [
                "date",
                "price_usd",
                "sma_20",
                "sma_50",
                "rsi_14",
                "macd",
                "volatility_20"
            ]
        ].tail(5).to_string(index=False)
    )

    return df


if __name__ == "__main__":
    analyze_eth()
