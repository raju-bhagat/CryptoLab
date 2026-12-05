
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "eth_analysis.csv"
OUTPUT_FILE = BASE_DIR / "data" / "eth_backtest_results.csv"
TRADES_FILE = BASE_DIR / "data" / "eth_trades.csv"

INITIAL_CAPITAL = 1000.0
FEE_RATE = 0.001
TRADING_DAYS = 365


def build_trade_records(df):
    trades = []
    open_trade = None
    previous_position = 0.0

    for i, row in df.iterrows():
        position = float(row["position"])
        change = position - previous_position

        if change > 0 and open_trade is None:
            starting_equity = (
                INITIAL_CAPITAL
                if i == 0
                else float(df.iloc[i - 1]["strategy_equity"])
            )

            open_trade = {
                "entry_date": row["date"].isoformat(),
                "entry_price": float(row["price_usd"]),
                "starting_equity": starting_equity
            }

        elif change < 0 and open_trade is not None:
            ending_equity = float(row["strategy_equity"])
            starting_equity = open_trade["starting_equity"]

            profit = ending_equity - starting_equity

            trades.append({
                "trade_number": len(trades) + 1,
                "entry_date": open_trade["entry_date"],
                "exit_date": row["date"].isoformat(),
                "entry_price": round(open_trade["entry_price"], 2),
                "exit_price": round(float(row["price_usd"]), 2),
                "profit_usd": round(profit, 2),
                "return_pct": round(
                    (profit / starting_equity) * 100, 2
                ),
                "result": "WIN" if profit > 0 else "LOSS"
            })

            open_trade = None

        previous_position = position

    return trades


def calculate_sharpe_ratio(df):
    daily_equity = (
        df.set_index("date")["strategy_equity"]
        .resample("1D")
        .last()
        .ffill()
    )

    daily_returns = daily_equity.pct_change().dropna()

    if len(daily_returns) < 2:
        return 0.0

    std = daily_returns.std()

    if std == 0 or pd.isna(std):
        return 0.0

    return float(
        np.sqrt(TRADING_DAYS)
        * daily_returns.mean()
        / std
    )


def run_backtest():
    print("CryptoLab Advanced Backtesting Engine Started")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Analysis file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = ["date", "price_usd", "sma_20", "sma_50"]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )

    for column in required[1:]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=required)
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Not enough valid historical data.")

    # SMA crossover strategy
    df["signal"] = (
        df["sma_20"] > df["sma_50"]
    ).astype(int)

    # Execute signals on the next available row
    df["position"] = (
        df["signal"].shift(1).fillna(0)
    )

    # Market returns
    df["market_return"] = (
        df["price_usd"].pct_change().fillna(0)
    )

    previous_position = (
        df["position"].shift(1).fillna(0)
    )

    df["position_change"] = (
        df["position"] - previous_position
    )

    # Transaction fees
    df["transaction_cost"] = (
        df["position_change"].abs() * FEE_RATE
    )

    # Strategy returns after fees
    df["strategy_return"] = (
        df["position"] * df["market_return"]
        - df["transaction_cost"]
    )

    # Portfolio equity
    df["strategy_equity"] = (
        INITIAL_CAPITAL
        * (1 + df["strategy_return"]).cumprod()
    )

    # Buy-and-hold benchmark
    df["benchmark_equity"] = (
        INITIAL_CAPITAL
        * (1 + df["market_return"]).cumprod()
    )

    df["equity_peak"] = (
        df["strategy_equity"].cummax()
    )

    df["drawdown_pct"] = (
        (df["strategy_equity"] / df["equity_peak"] - 1)
        * 100
    )

    # Compatibility with the existing dashboard
    df["equity"] = df["strategy_equity"]

    # Build completed trade records
    trades = build_trade_records(df)

    trades_df = pd.DataFrame(trades)

    if trades:
        winning = [
            t for t in trades if t["profit_usd"] > 0
        ]

        losing = [
            t for t in trades if t["profit_usd"] < 0
        ]

        gross_profit = sum(
            t["profit_usd"] for t in winning
        )

        gross_loss = abs(sum(
            t["profit_usd"] for t in losing
        ))

        win_rate = len(winning) / len(trades) * 100

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0 else None
        )

        average_trade_return = np.mean([
            t["return_pct"] for t in trades
        ])

    else:
        winning = []
        losing = []
        win_rate = 0.0
        profit_factor = None
        average_trade_return = None

    entries = int((df["position_change"] > 0).sum())
    exits = int((df["position_change"] < 0).sum())

    final_equity = float(df["strategy_equity"].iloc[-1])
    benchmark_equity = float(df["benchmark_equity"].iloc[-1])

    total_return = (
        final_equity / INITIAL_CAPITAL - 1
    ) * 100

    benchmark_return = (
        benchmark_equity / INITIAL_CAPITAL - 1
    ) * 100

    sharpe_ratio = calculate_sharpe_ratio(df)

    metrics = {
        "coin": "Ethereum",
        "symbol": "ETH",
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return, 2),
        "benchmark_final_equity": round(benchmark_equity, 2),
        "buy_and_hold_return_pct": round(benchmark_return, 2),
        "max_drawdown_pct": round(
            float(df["drawdown_pct"].min()), 2
        ),
        "entries": entries,
        "exits": exits,
        "completed_trades": len(trades),
        "winning_trades": len(winning),
        "losing_trades": len(losing),
        "win_rate_pct": round(float(win_rate), 2),
        "profit_factor": (
            round(float(profit_factor), 3)
            if profit_factor is not None else None
        ),
        "average_trade_return_pct": (
            round(float(average_trade_return), 2)
            if average_trade_return is not None else None
        ),
        "sharpe_ratio": round(sharpe_ratio, 3),
        "transaction_fee_pct": FEE_RATE * 100,
        "data_points": len(df),
        "start_date": str(df["date"].iloc[0]),
        "end_date": str(df["date"].iloc[-1]),
        "status": "success"
    }

    output_columns = [
        "date",
        "price_usd",
        "sma_20",
        "sma_50",
        "signal",
        "position",
        "position_change",
        "market_return",
        "strategy_return",
        "transaction_cost",
        "strategy_equity",
        "equity",
        "benchmark_equity",
        "equity_peak",
        "drawdown_pct"
    ]

    df[output_columns].to_csv(
        OUTPUT_FILE, index=False
    )

    trades_df.to_csv(
        TRADES_FILE, index=False
    )

    print("\nAdvanced backtest completed!")
    print(f"Final equity: ${final_equity:.2f}")
    print(f"Strategy return: {total_return:.2f}%")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Completed trades: {len(trades)}")
    print(f"Sharpe ratio: {sharpe_ratio:.3f}")
    print(f"Results: {OUTPUT_FILE}")
    print(f"Trades: {TRADES_FILE}")

    return metrics


if __name__ == "__main__":
    result = run_backtest()
    print("\nBACKTEST METRICS:")
    print(result)
