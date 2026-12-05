
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI(title="CryptoLab")

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "data" / "eth_analysis.csv"

INITIAL_CAPITAL = 1000.0
TRANSACTION_COST = 0.001  # 0.1%


def load_data():
    if not CSV_FILE.exists():
        raise FileNotFoundError("ETH analysis CSV not found")

    df = pd.read_csv(CSV_FILE)

    required = [
        "date", "price_usd", "sma_20", "sma_50",
        "rsi_14", "macd", "macd_signal",
        "macd_histogram"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["date"] = (
        pd.to_datetime(df["date"], errors="coerce", utc=True)
        .dt.tz_localize(None)
    )

    numeric_columns = [
        "price_usd", "sma_20", "sma_50",
        "rsi_14", "macd", "macd_signal",
        "macd_histogram"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)

    df["ema_20"] = df["price_usd"].ewm(
        span=20, adjust=False
    ).mean()

    df["ema_50"] = df["price_usd"].ewm(
        span=50, adjust=False
    ).mean()

    return df


def filter_date_range(df, start_date=None, end_date=None):

    df = df.copy()
    df["date"] = (
        pd.to_datetime(df["date"], errors="coerce", utc=True)
        .dt.tz_localize(None)
    )

    if start_date:
        start = pd.to_datetime(
            start_date, errors="coerce", utc=True
        ).tz_localize(None)
        if pd.isna(start):
            raise ValueError("Invalid start date")

        df = df[df["date"] >= start]

    if end_date:
        end = pd.to_datetime(
            end_date, errors="coerce", utc=True
        ).tz_localize(None)
        if pd.isna(end):
            raise ValueError("Invalid end date")

        # Include the entire selected end date.
        end = end + pd.Timedelta(days=1)
        df = df[df["date"] < end]

    if len(df) < 2:
        raise ValueError(
            "Select a date range containing at least two records."
        )

    return df.reset_index(drop=True)


def run_backtest(df):
    """Historical SMA crossover paper simulation."""

    bt = df.copy()

    bt = bt.dropna(
        subset=["price_usd", "sma_20", "sma_50"]
    ).copy()

    if len(bt) < 2:
        raise ValueError("Not enough valid data for backtesting")

    if (bt["price_usd"] <= 0).any():
        raise ValueError("ETH prices must be positive")

    # Signal based on each day's closing data.
    bt["signal"] = (
        bt["sma_20"] > bt["sma_50"]
    ).astype(int)

    # Apply signal from the following day.
    bt["position"] = bt["signal"].shift(1).fillna(0)

    # Daily ETH returns.
    bt["market_return"] = (
        bt["price_usd"].pct_change().fillna(0)
    )

    # Transaction costs when position changes.
    bt["turnover"] = (
        bt["position"].diff().abs()
    ).fillna(0)

    bt["transaction_cost"] = (
        bt["turnover"] * TRANSACTION_COST
    )

    # Strategy return after transaction costs.
    bt["strategy_return"] = (
        bt["position"] * bt["market_return"]
        - bt["transaction_cost"]
    )

    bt["equity"] = (
        INITIAL_CAPITAL
        * (1 + bt["strategy_return"]).cumprod()
    )

    bt["buy_hold_equity"] = (
        INITIAL_CAPITAL
        * (1 + bt["market_return"]).cumprod()
    )

    bt["equity_peak"] = bt["equity"].cummax()

    bt["drawdown"] = (
        bt["equity"] / bt["equity_peak"] - 1
    )

    return bt


def create_chart(df, bt):

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.40, 0.16, 0.18, 0.26],
        subplot_titles=[
            "Ethereum Price | SMA | EMA",
            "Relative Strength Index",
            "MACD Analysis",
            "Backtest Equity Curve"
        ]
    )

    # Price and moving averages.
    for column, name in [
        ("price_usd", "ETH Price"),
        ("sma_20", "SMA 20"),
        ("sma_50", "SMA 50"),
        ("ema_20", "EMA 20"),
        ("ema_50", "EMA 50")
    ]:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df[column],
                name=name,
                mode="lines"
            ),
            row=1, col=1
        )

    # RSI.
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["rsi_14"],
            name="RSI 14"
        ),
        row=2, col=1
    )

    fig.add_hline(
        y=70, line_dash="dash",
        row=2, col=1
    )

    fig.add_hline(
        y=30, line_dash="dash",
        row=2, col=1
    )

    # MACD.
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["macd"],
            name="MACD"
        ),
        row=3, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["macd_signal"],
            name="Signal"
        ),
        row=3, col=1
    )

    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["macd_histogram"],
            name="Histogram"
        ),
        row=3, col=1
    )

    # Backtest equity curve.
    fig.add_trace(
        go.Scatter(
            x=bt["date"],
            y=bt["equity"],
            name="SMA Strategy",
            mode="lines"
        ),
        row=4, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=bt["date"],
            y=bt["buy_hold_equity"],
            name="ETH Buy & Hold",
            mode="lines",
            line=dict(dash="dash")
        ),
        row=4, col=1
    )

    fig.update_layout(
        template="plotly_dark",
        height=1200,
        hovermode="x unified",
        title="CryptoLab Ethereum Research & Backtesting",
        margin=dict(l=40, r=30, t=90, b=40)
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn"
    )


@app.get("/", response_class=HTMLResponse)
def home(start_date: str = None, end_date: str = None):

    try:
        df = load_data()

        all_dates = df["date"]

        minimum_date = all_dates.min().date().isoformat()
        maximum_date = all_dates.max().date().isoformat()

        selected_start = start_date or minimum_date
        selected_end = end_date or maximum_date

        df = filter_date_range(
            df,
            selected_start,
            selected_end
        )

        bt = run_backtest(df)

        latest = df.iloc[-1]
        final = bt.iloc[-1]

        chart = create_chart(df, bt)

        price = f"${latest['price_usd']:,.2f}"
        rsi = f"{latest['rsi_14']:.2f}"

        ending_equity = final["equity"]
        total_return = (
            ending_equity / INITIAL_CAPITAL - 1
        ) * 100

        max_drawdown = bt["drawdown"].min() * 100

        buy_hold_return = (
            final["buy_hold_equity"] / INITIAL_CAPITAL - 1
        ) * 100

        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>CryptoLab Dashboard</title>
            <meta name="viewport"
                  content="width=device-width, initial-scale=1">

            <style>
                body {{
                    margin: 0;
                    padding: 25px;
                    background: #0b1120;
                    color: white;
                    font-family: Arial;
                }}

                header {{
                    padding: 20px;
                    background: #172338;
                    border-radius: 12px;
                    margin-bottom: 20px;
                }}

                .cards {{
                    display: grid;
                    grid-template-columns:
                    repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                }}

                .card {{
                    background: #172338;
                    padding: 22px;
                    border-radius: 12px;
                }}

                .value {{
                    font-size: 26px;
                    font-weight: bold;
                }}

                .chart {{
                    margin-top: 25px;
                    background: #172338;
                    padding: 15px;
                    border-radius: 12px;
                }}

                .note {{
                    color: #aab7ca;
                    font-size: 14px;
                }}

                input[type="date"] {{
                    display: block;
                    padding: 12px;
                    margin: 10px 0 18px;
                    border-radius: 8px;
                    border: 1px solid #334155;
                    background: #0b1120;
                    color: white;
                }}

                button {{
                    padding: 12px 20px;
                    background: #2563eb;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    cursor: pointer;
                    font-weight: bold;
                }}

                form a {{
                    margin-left: 15px;
                    color: #60a5fa;
                }}
            </style>
        </head>

        <body>

            <header>
                <h1>CryptoLab</h1>
                <p>Ethereum Research Dashboard | ETH</p>
                <p>Historical market analysis and paper backtesting</p>
            </header>

            <h2>Backtesting Date Range</h2>

            <form method="get" class="card">
                <label>Start date</label>
                <input
                    type="date"
                    name="start_date"
                    value="{selected_start}"
                    min="{minimum_date}"
                    max="{maximum_date}"
                    required
                >

                <label>End date</label>
                <input
                    type="date"
                    name="end_date"
                    value="{selected_end}"
                    min="{minimum_date}"
                    max="{maximum_date}"
                    required
                >

                <button type="submit">Run Backtest</button>

                <a href="/">Reset date range</a>
            </form>

            <h2>Market Overview</h2>

            <div class="cards">

                <div class="card">
                    <p>Latest ETH Price</p>
                    <div class="value">{price}</div>
                </div>

                <div class="card">
                    <p>RSI (14)</p>
                    <div class="value">{rsi}</div>
                </div>

                <div class="card">
                    <p>Historical Records</p>
                    <div class="value">{len(df)}</div>
                </div>

                <div class="card">
                    <p>Latest Data</p>
                    <div class="value" style="font-size:18px">
                        {latest['date']}
                    </div>
                </div>

            </div>

            <h2>Historical Backtesting Results</h2>

            <div class="cards">

                <div class="card">
                    <p>Initial Capital</p>
                    <div class="value">${INITIAL_CAPITAL:,.2f}</div>
                </div>

                <div class="card">
                    <p>Ending Equity</p>
                    <div class="value">${ending_equity:,.2f}</div>
                </div>

                <div class="card">
                    <p>Strategy Return</p>
                    <div class="value">{total_return:.2f}%</div>
                </div>

                <div class="card">
                    <p>Maximum Drawdown</p>
                    <div class="value">{max_drawdown:.2f}%</div>
                </div>

                <div class="card">
                    <p>ETH Buy & Hold Return</p>
                    <div class="value">{buy_hold_return:.2f}%</div>
                </div>

            </div>

            <div class="chart">
                {chart}
            </div>

            <p class="note">
                Simulation assumptions: SMA 20/50 crossover,
                0.1% transaction cost per position change,
                no leverage, and no live trading.
            </p>

            <p>CryptoLab | Educational Research Platform</p>

        </body>
        </html>
        """

    except Exception as error:
        return HTMLResponse(
            f"<h1>CryptoLab Error</h1><p>{error}</p>",
            status_code=500
        )


@app.get("/health")
def health():
    return {
        "project": "CryptoLab",
        "status": "Running"
    }


@app.get("/api/backtest")
def backtest_api():
    bt = run_backtest(load_data())

    return {
        "initial_capital": INITIAL_CAPITAL,
        "ending_equity": round(float(bt.iloc[-1]["equity"]), 2),
        "strategy_return_pct": round(
            float((bt.iloc[-1]["equity"] / INITIAL_CAPITAL - 1) * 100),
            2
        ),
        "max_drawdown_pct": round(
            float(bt["drawdown"].min() * 100), 2
        ),
        "buy_hold_return_pct": round(
            float(
                (bt.iloc[-1]["buy_hold_equity"]
                 / INITIAL_CAPITAL - 1) * 100
            ), 2
        ),
        "records": len(bt)
    }
