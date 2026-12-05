
import numpy as np
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "eth_prices.csv"
OUTPUT_FILE = BASE_DIR / "data" / "technical_indicators.csv"


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0), 100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0), 0
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0), 50
    )

    return rsi


def calculate_indicators(df):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    for column in [
        "price_usd",
        "volume_usd",
        "market_cap_usd"
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(
        subset=["date", "price_usd"]
    )

    df = df[
        df["price_usd"] > 0
    ].copy()

    df = df.sort_values("date")

    df = df.drop_duplicates(
        subset=["date"],
        keep="last"
    ).reset_index(drop=True)

    price = df["price_usd"]
    volume = df["volume_usd"]

    # =================================
    # 1. PRICE RETURNS
    # =================================

    df["return_1d"] = price.pct_change(1) * 100
    df["return_3d"] = price.pct_change(3) * 100
    df["return_7d"] = price.pct_change(7) * 100
    df["return_14d"] = price.pct_change(14) * 100

    # =================================
    # 2. SIMPLE MOVING AVERAGES
    # =================================

    for period in [7, 14, 20, 50]:
        df[f"sma_{period}"] = price.rolling(
            period,
            min_periods=period
        ).mean()

    df["price_sma20_ratio"] = (
        price / df["sma_20"]
    )

    df["price_sma50_ratio"] = (
        price / df["sma_50"]
    )

    # =================================
    # 3. EXPONENTIAL MOVING AVERAGES
    # =================================

    for period in [12, 26]:
        df[f"ema_{period}"] = price.ewm(
            span=period,
            adjust=False
        ).mean()

    df["ema_cross"] = (
        df["ema_12"] - df["ema_26"]
    )

    # =================================
    # 4. RSI
    # =================================

    df["rsi_14"] = calculate_rsi(
        price,
        period=14
    )

    # =================================
    # 5. MACD
    # =================================

    df["macd"] = (
        df["ema_12"] - df["ema_26"]
    )

    df["macd_signal"] = df["macd"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["macd_histogram"] = (
        df["macd"] - df["macd_signal"]
    )

    # =================================
    # 6. BOLLINGER BANDS
    # =================================

    df["bb_middle"] = price.rolling(20).mean()

    bb_std = price.rolling(20).std()

    df["bb_upper"] = (
        df["bb_middle"] + 2 * bb_std
    )

    df["bb_lower"] = (
        df["bb_middle"] - 2 * bb_std
    )

    df["bb_width_pct"] = (
        (df["bb_upper"] - df["bb_lower"])
        / df["bb_middle"] * 100
    )

    df["bb_position"] = (
        (price - df["bb_lower"])
        / (df["bb_upper"] - df["bb_lower"])
    )

    # =================================
    # 7. MOMENTUM
    # =================================

    df["momentum_10"] = (
        price - price.shift(10)
    )

    df["roc_10"] = (
        price.pct_change(10) * 100
    )

    df["roc_20"] = (
        price.pct_change(20) * 100
    )

    # =================================
    # 8. VOLATILITY
    # =================================

    daily_returns = price.pct_change()

    df["volatility_7d"] = (
        daily_returns.rolling(7).std()
        * np.sqrt(365) * 100
    )

    df["volatility_14d"] = (
        daily_returns.rolling(14).std()
        * np.sqrt(365) * 100
    )

    # =================================
    # 9. VOLUME INDICATORS
    # =================================

    df["volume_sma20"] = volume.rolling(20).mean()

    df["volume_ratio"] = (
        volume / df["volume_sma20"]
    )

    price_direction = np.sign(price.diff())

    signed_volume = (
        price_direction * volume.fillna(0)
    )

    df["obv"] = signed_volume.cumsum()

    df["obv_change_7d"] = (
        df["obv"].diff(7)
    )

    # =================================
    # 10. MARKET CAPITALIZATION
    # =================================

    df["market_cap_change_7d"] = (
        df["market_cap_usd"].pct_change(7) * 100
    )

    # =================================
    # 11. TECHNICAL SIGNAL SCORING
    # =================================

    bullish_conditions = pd.DataFrame({
        "price_above_sma20": price > df["sma_20"],
        "sma20_above_sma50": df["sma_20"] > df["sma_50"],
        "macd_bullish": df["macd"] > df["macd_signal"],
        "rsi_bullish": df["rsi_14"] > 55
    })

    bearish_conditions = pd.DataFrame({
        "price_below_sma20": price < df["sma_20"],
        "sma20_below_sma50": df["sma_20"] < df["sma_50"],
        "macd_bearish": df["macd"] < df["macd_signal"],
        "rsi_bearish": df["rsi_14"] < 45
    })

    df["bullish_score"] = (
        bullish_conditions.sum(axis=1)
    )

    df["bearish_score"] = (
        bearish_conditions.sum(axis=1)
    )

    df["technical_score"] = (
        df["bullish_score"] - df["bearish_score"]
    )

    df["technical_signal"] = np.select(
        [
            df["technical_score"] >= 2,
            df["technical_score"] <= -2
        ],
        [
            "BULLISH",
            "BEARISH"
        ],
        default="NEUTRAL"
    )

    # =================================
    # 12. DATA QUALITY
    # =================================

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


def run_engine():

    print("=" * 55)
    print("CRYPTOLAB TECHNICAL INDICATOR ENGINE")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Price data not found: {INPUT_FILE}"
        )

    source = pd.read_csv(INPUT_FILE)

    required = {
        "date",
        "price_usd",
        "volume_usd",
        "market_cap_usd"
    }

    missing = required - set(source.columns)

    if missing:
        raise ValueError(
            f"Missing input columns: {sorted(missing)}"
        )

    result = calculate_indicators(source)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Input records:", len(source))
    print("Output records:", len(result))
    print("Indicators generated:", len(result.columns))
    print("Output:", OUTPUT_FILE)

    if not result.empty:

        latest = result.iloc[-1]

        print("\nLATEST ETH TECHNICAL ANALYSIS")
        print("-" * 55)

        print(
            "ETH Price:",
            f"${latest['price_usd']:,.2f}"
        )

        print(
            "RSI 14:",
            round(latest["rsi_14"], 2)
        )

        print(
            "MACD:",
            round(latest["macd"], 4)
        )

        print(
            "MACD Signal:",
            round(latest["macd_signal"], 4)
        )

        print(
            "Bollinger Position:",
            round(latest["bb_position"], 4)
            if pd.notna(latest["bb_position"])
            else "N/A"
        )

        print(
            "Bullish Score:",
            int(latest["bullish_score"])
        )

        print(
            "Bearish Score:",
            int(latest["bearish_score"])
        )

        print(
            "Technical Score:",
            int(latest["technical_score"])
        )

        print(
            "Technical Signal:",
            latest["technical_signal"]
        )

    print("\nENGINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    run_engine()
