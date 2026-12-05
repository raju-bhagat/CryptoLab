import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

PRICE_FILE = DATA_DIR / "eth_prices.csv"
RESULT_FILE = DATA_DIR / "ema_volume_strategy_v5.csv"

FEE_RATE = 0.001  # Illustrative 0.1% per position change


def run_strategy():

    df = pd.read_csv(PRICE_FILE)

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    for col in ["price_usd", "volume_usd"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["date", "price_usd", "volume_usd"]
    ).sort_values("date")

    df["day"] = df["date"].dt.floor("D")

    df = (
        df.groupby("day")
        .tail(1)
        .set_index("day")
        .sort_index()
    )

    close = df["price_usd"]
    volume = df["volume_usd"]

    # EMA indicators
    df["ema_9"] = close.ewm(
        span=9, adjust=False
    ).mean()

    df["ema_20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    # Volume confirmation
    df["volume_ma20"] = volume.rolling(20).mean()

    df["volume_confirmed"] = (
        volume > df["volume_ma20"]
    )

    # Crossover detection
    bullish = (
        (df["ema_9"] > df["ema_20"]) &
        (df["ema_9"].shift(1) <= df["ema_20"].shift(1))
    )

    bearish = (
        (df["ema_9"] < df["ema_20"]) &
        (df["ema_9"].shift(1) >= df["ema_20"].shift(1))
    )

    # Entry and exit conditions
    entry = (
        bullish &
        df["volume_confirmed"] &
        (close > df["ema_20"])
    )

    exit_signal = (
        bearish &
        df["volume_confirmed"]
    ) | (close < df["ema_20"])

    # Long-only research position
    position = []
    holding = 0

    for i in range(len(df)):

        if entry.iloc[i]:
            holding = 1

        elif exit_signal.iloc[i]:
            holding = 0

        position.append(holding)

    df["position"] = position

    # Next-day returns: avoid using today's signal
    # for today's price movement.
    df["market_return"] = close.pct_change()

    df["held_position"] = df["position"].shift(1)

    df["turnover"] = (
        df["position"].diff().abs().shift(1)
    )

    df["strategy_return"] = (
        df["held_position"] * df["market_return"]
        - df["turnover"].fillna(0) * FEE_RATE
    )

    # Exclude gaps between UTC calendar days
    consecutive = (
        df.index.to_series().diff()
        == pd.Timedelta(days=1)
    )

    df.loc[~consecutive, "strategy_return"] = np.nan

    df["strategy_equity"] = (
        1 + df["strategy_return"].fillna(0)
    ).cumprod()

    df["buy_hold_equity"] = (
        1 + df["market_return"].fillna(0)
    ).cumprod()

    # Performance statistics
    returns = df["strategy_return"].dropna()

    total_return = (
        df["strategy_equity"].iloc[-1] - 1
    ) * 100

    buy_hold_return = (
        df["buy_hold_equity"].iloc[-1] - 1
    ) * 100

    if len(returns) > 1 and returns.std() > 0:
        sharpe = (
            returns.mean() / returns.std()
        ) * np.sqrt(365)
    else:
        sharpe = 0

    drawdown = (
        df["strategy_equity"] /
        df["strategy_equity"].cummax() - 1
    )

    max_drawdown = drawdown.min() * 100

    trades = int(
        (df["position"].diff() == 1).sum()
    )

    df.to_csv(RESULT_FILE)

    print("\nCRYPTOLAB V5.0 - EMA 9/20 VOLUME STRATEGY")
    print("=" * 50)

    print(f"Total observations: {len(df)}")
    print(f"Entry trades: {trades}")
    print(f"Strategy return: {total_return:.2f}%")
    print(f"Buy & Hold return: {buy_hold_return:.2f}%")
    print(f"Sharpe ratio: {sharpe:.3f}")
    print(f"Maximum drawdown: {max_drawdown:.2f}%")

    print(f"\nResults saved: {RESULT_FILE}")


if __name__ == "__main__":
    run_strategy()
