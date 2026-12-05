
import pandas as pd


def run_backtest(file_path):

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").copy()

    # Educational SMA crossover strategy
    df["sma_20"] = pd.to_numeric(
        df["sma_20"], errors="coerce"
    )

    df["sma_50"] = pd.to_numeric(
        df["sma_50"], errors="coerce"
    )

    df["signal"] = 0

    df.loc[
        df["sma_20"] > df["sma_50"], "signal"
    ] = 1

    df.loc[
        df["sma_20"] <= df["sma_50"], "signal"
    ] = 0

    # Apply signals to the following period
    df["position"] = df["signal"].shift(1).fillna(0)

    df["market_return"] = (
        pd.to_numeric(df["price_usd"]).pct_change()
    )

    df["strategy_return"] = (
        df["position"] * df["market_return"]
    )

    df["equity"] = (
        1 + df["strategy_return"].fillna(0)
    ).cumprod()

    total_return = (df["equity"].iloc[-1] - 1) * 100

    print("\nCRYPTO LAB BACKTEST")
    print("-------------------")
    print("Historical records:", len(df))
    print(f"Strategy return: {total_return:.2f}%")

    return df


if __name__ == "__main__":

    result = run_backtest(
        "data/eth_analysis.csv"
    )

    result.to_csv(
        "data/eth_backtest_results.csv",
        index=False
    )

    print("\nBacktest completed!")
