
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================
# CRYPTOLAB STRATEGY COMPARISON ENGINE
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "eth_analysis.csv"

OUTPUT_FILE = (
    BASE_DIR / "data" / "strategy_comparison.csv"
)

INITIAL_CAPITAL = 1000.0
FEE_RATE = 0.001

# =====================================
# LOAD HISTORICAL DATA
# =====================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = ["date", "price_usd"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    df["price_usd"] = pd.to_numeric(
        df["price_usd"], errors="coerce"
    )

    df = df.dropna(
        subset=["date", "price_usd"]
    )

    df = df[df["price_usd"] > 0]

    df = (
        df.sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )

    if len(df) < 51:
        raise ValueError(
            "At least 51 historical price records are required."
        )

    return df


# =====================================
# RUN INDIVIDUAL STRATEGY
# =====================================

def calculate_strategy(df, fast_period, slow_period):

    result = df.copy()

    fast_name = f"sma_{fast_period}"
    slow_name = f"sma_{slow_period}"

    result[fast_name] = (
        result["price_usd"]
        .rolling(fast_period)
        .mean()
    )

    result[slow_name] = (
        result["price_usd"]
        .rolling(slow_period)
        .mean()
    )

    # Trading signal
    signal = (
        result[fast_name] > result[slow_name]
    ).astype(int)

    # Execute on the following available record
    position = signal.shift(1).fillna(0)

    # Market return
    market_return = (
        result["price_usd"].pct_change().fillna(0)
    )

    # Position changes and transaction costs
    position_change = (
        position.diff().fillna(position.iloc[0])
    )

    transaction_cost = (
        position_change.abs() * FEE_RATE
    )

    # Strategy return
    strategy_return = (
        position * market_return - transaction_cost
    )

    # Portfolio equity
    equity = (
        INITIAL_CAPITAL
        * (1 + strategy_return).cumprod()
    )

    # Maximum drawdown
    equity_peak = equity.cummax()

    drawdown = (
        (equity / equity_peak - 1) * 100
    )

    return {
        "equity": equity,
        "drawdown": drawdown,
        "position": position,
        "transaction_cost": transaction_cost,
        "position_change": position_change
    }


# =====================================
# MAIN COMPARISON
# =====================================

def run_comparison():

    print("\nCryptoLab Strategy Comparison")
    print("=============================")

    df = load_data()

    # SMA 10/30
    sma_10_30 = calculate_strategy(
        df, 10, 30
    )

    # SMA 20/50
    sma_20_50 = calculate_strategy(
        df, 20, 50
    )

    # Buy and Hold
    market_return = (
        df["price_usd"].pct_change().fillna(0)
    )

    buy_hold_equity = (
        INITIAL_CAPITAL
        * (1 + market_return).cumprod()
    )

    buy_hold_drawdown = (
        buy_hold_equity
        / buy_hold_equity.cummax() - 1
    ) * 100

    # =================================
    # BUILD COMPARISON DATASET
    # =================================

    output = pd.DataFrame({
        "date": df["date"],
        "price_usd": df["price_usd"],

        "sma_10_30_equity": sma_10_30["equity"],
        "sma_20_50_equity": sma_20_50["equity"],
        "buy_hold_equity": buy_hold_equity,

        "sma_10_30_drawdown": sma_10_30["drawdown"],
        "sma_20_50_drawdown": sma_20_50["drawdown"],
        "buy_hold_drawdown": buy_hold_drawdown,

        "sma_10_30_position": sma_10_30["position"],
        "sma_20_50_position": sma_20_50["position"]
    })

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # =================================
    # PERFORMANCE SUMMARY
    # =================================

    strategies = {
        "SMA 10/30": sma_10_30,
        "SMA 20/50": sma_20_50,
        "Buy and Hold": {
            "equity": buy_hold_equity,
            "drawdown": buy_hold_drawdown,
            "position_change": pd.Series(
                0.0, index=df.index
            )
        }
    }

    summary = []

    for name, data in strategies.items():

        equity = data["equity"]

        final_equity = float(equity.iloc[-1])

        total_return = (
            final_equity / INITIAL_CAPITAL - 1
        ) * 100

        max_drawdown = float(
            data["drawdown"].min()
        )

        changes = data["position_change"]

        entries = int((changes > 0).sum())

        exits = int((changes < 0).sum())

        summary.append({
            "strategy": name,
            "initial_capital": INITIAL_CAPITAL,
            "final_equity": round(final_equity, 2),
            "total_return_pct": round(total_return, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "entries": entries,
            "exits": exits
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        BASE_DIR / "data" / "strategy_summary.csv",
        index=False
    )

    print("\nSTRATEGY PERFORMANCE")
    print("====================")

    print(
        summary_df.to_string(index=False)
    )

    print("\nComparison files saved successfully.")

    return summary_df


if __name__ == "__main__":
    run_comparison()
