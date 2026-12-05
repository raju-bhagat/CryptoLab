import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "v52"

PRICE_FILE = DATA_DIR / "eth_prices.csv"
RESULT_FILE = OUTPUT_DIR / "ema_volume_strategy_v52.csv"

FEE_RATE = 0.001  # Illustrative 0.1% per position change
TRADING_DAYS = 365


def load_daily_data():
    if not PRICE_FILE.exists():
        raise FileNotFoundError(f"Price file not found: {PRICE_FILE}")

    df = pd.read_csv(PRICE_FILE)

    required = ["date", "price_usd", "volume_usd"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    for col in ["price_usd", "volume_usd"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["date", "price_usd", "volume_usd"]
    )

    df = df[
        (df["price_usd"] > 0) &
        (df["volume_usd"] >= 0)
    ].sort_values("date")

    df["day"] = df["date"].dt.floor("D")

    # One final available observation per UTC day.
    df = (
        df.groupby("day", sort=True)
        .tail(1)
        .set_index("day")
        .sort_index()
    )

    if len(df) < 60:
        raise ValueError(
            f"Not enough daily observations: {len(df)}"
        )

    return df


def calculate_strategy(df):
    close = df["price_usd"]
    volume = df["volume_usd"]

    # Indicators
    df["ema_9"] = close.ewm(
        span=9, adjust=False
    ).mean()

    df["ema_20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    df["volume_ma20"] = volume.rolling(
        window=20, min_periods=20
    ).mean()

    df["volume_ratio"] = (
        volume / df["volume_ma20"].replace(0, np.nan)
    )

    df["volume_confirmed"] = (
        volume > df["volume_ma20"]
    )

    # Signals calculated using the current completed daily row.
    bullish = (
        (df["ema_9"] > df["ema_20"]) &
        (df["ema_9"].shift(1) <= df["ema_20"].shift(1))
    )

    bearish = (
        (df["ema_9"] < df["ema_20"]) &
        (df["ema_9"].shift(1) >= df["ema_20"].shift(1))
    )

    entry = (
        bullish &
        df["volume_confirmed"] &
        (close > df["ema_20"])
    )

    exit_signal = (
        bearish & df["volume_confirmed"]
    ) | (close < df["ema_20"])

    # Long-only position state.
    # A signal at today's close affects the next return interval.
    positions = []
    holding = 0

    for i in range(len(df)):
        if holding == 1 and exit_signal.iloc[i]:
            holding = 0
        elif holding == 0 and entry.iloc[i]:
            holding = 1

        positions.append(holding)

    df["entry_signal"] = entry.astype(int)
    df["exit_signal"] = exit_signal.astype(int)
    df["position"] = positions

    # Close-to-close returns.
    df["market_return"] = close.pct_change()

    # Yesterday's position earns today's close-to-close return.
    df["held_position"] = df["position"].shift(1)

    # Today's return interval includes the position change
    # made at the previous day's close.
    df["turnover"] = (
        df["position"].diff().abs().shift(1)
    )

    df["transaction_cost"] = (
        df["turnover"].fillna(0) * FEE_RATE
    )

    df["gross_strategy_return"] = (
        df["held_position"] * df["market_return"]
    )

    df["strategy_return"] = (
        df["gross_strategy_return"] -
        df["transaction_cost"]
    )

    # Apply the same missing-calendar-day exclusion
    # to both the strategy and benchmark.
    date_gap = (
        df.index.to_series().diff() != pd.Timedelta(days=1)
    )

    df["valid_interval"] = ~date_gap

    df.loc[date_gap, "strategy_return"] = np.nan
    df.loc[date_gap, "market_return"] = np.nan

    # Equity curves start at 1.0.
    df["strategy_equity"] = (
        1 + df["strategy_return"].fillna(0)
    ).cumprod()

    df["buy_hold_equity"] = (
        1 + df["market_return"].fillna(0)
    ).cumprod()

    return df


def calculate_metrics(df):
    strategy = df["strategy_return"].dropna()
    benchmark = df["market_return"].dropna()

    total_return = (
        df["strategy_equity"].iloc[-1] - 1
    ) * 100

    buy_hold_return = (
        df["buy_hold_equity"].iloc[-1] - 1
    ) * 100

    if len(strategy) > 1 and strategy.std() > 0:
        sharpe = (
            strategy.mean() / strategy.std()
        ) * np.sqrt(TRADING_DAYS)
    else:
        sharpe = 0.0

    volatility = (
        strategy.std() * np.sqrt(TRADING_DAYS) * 100
        if len(strategy) > 1 else 0.0
    )

    drawdown = (
        df["strategy_equity"] /
        df["strategy_equity"].cummax() - 1
    )

    max_drawdown = drawdown.min() * 100

    gains = strategy[strategy > 0].sum()
    losses = abs(strategy[strategy < 0].sum())

    profit_factor = (
        gains / losses if losses > 0
        else (float("inf") if gains > 0 else 0.0)
    )

    entries = int(
        (df["position"].diff() == 1).sum()
    )

    exits = int(
        (df["position"].diff() == -1).sum()
    )

    valid_intervals = int(strategy.count())

    excluded_intervals = int(
        df["market_return"].isna().sum()
    )

    metrics = {
        "observations": len(df),
        "valid_intervals": valid_intervals,
        "excluded_intervals": excluded_intervals,
        "entry_trades": entries,
        "exit_trades": exits,
        "open_position_at_end": int(df["position"].iloc[-1]),
        "strategy_return_pct": total_return,
        "buy_hold_return_pct": buy_hold_return,
        "sharpe_ratio": sharpe,
        "annualized_volatility_pct": volatility,
        "maximum_drawdown_pct": max_drawdown,
        "profit_factor": profit_factor,
        "total_transaction_cost_pct": (
            df["transaction_cost"].sum() * 100
        ),
    }

    return metrics


def run_strategy():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_daily_data()
    df = calculate_strategy(df)
    metrics = calculate_metrics(df)

    df.to_csv(RESULT_FILE)

    print("\nCRYPTOLAB V5.2 - EMA 9/20 VOLUME RESEARCH")
    print("=" * 55)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")

    print("\nResults saved:")
    print(RESULT_FILE)


if __name__ == "__main__":
    run_strategy()
