
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="CryptoLab Risk Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SUMMARY_FILE = DATA_DIR / "strategy_summary.csv"
COMPARISON_FILE = DATA_DIR / "strategy_comparison.csv"
TRADES_FILE = DATA_DIR / "eth_trades.csv"
AI_FILE = DATA_DIR / "ai_prediction.csv"

st.title("🚀 CryptoLab")
st.subheader("Advanced Risk Analysis & Performance")

@st.cache_data
def load_data():
    summary = pd.read_csv(SUMMARY_FILE)
    comparison = pd.read_csv(COMPARISON_FILE)
    trades = pd.read_csv(TRADES_FILE)

    comparison["date"] = pd.to_datetime(
        comparison["date"], utc=True
    )

    trades["exit_date"] = pd.to_datetime(
        trades["exit_date"], utc=True, errors="coerce"
    )

    return summary, comparison, trades


try:
    summary, comparison, trades = load_data()

    # Advanced Risk Analytics
    st.header("⚠️ Advanced Risk Analytics")

    if AI_FILE.exists():
        ai = pd.read_csv(AI_FILE)

        if not ai.empty:
            prediction = ai.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Latest ETH Price",
                f"${float(prediction['latest_price_usd']):,.2f}"
            )

            col2.metric(
                "Predicted Direction",
                str(prediction["predicted_direction"])
            )

            col3.metric(
                "UP Probability",
                f"{float(prediction['up_probability_pct']):.2f}%"
            )
        else:
            st.warning("AI prediction file is empty.")
    else:
        st.info("AI prediction not available yet.")

    # STRATEGY SUMMARY
    st.header("📈 Strategy Summary")

    if not summary.empty:
        st.dataframe(
            summary,
            use_container_width=True
        )

    # DATE FILTER
    st.header("📅 Historical Performance")

    min_date = comparison["date"].min()
    max_date = comparison["date"].max()

    if pd.notna(min_date) and pd.notna(max_date):
        date_range = st.date_input(
            "Select backtesting date range",
            value=(min_date.date(), max_date.date())
        )

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range

            filtered = comparison[
                (comparison["date"].dt.date >= start_date) &
                (comparison["date"].dt.date <= end_date)
            ].copy()
        else:
            filtered = comparison.copy()
    else:
        filtered = comparison.copy()

    # EQUITY CURVE
    if "equity" in filtered.columns:
        st.subheader("Portfolio Equity Curve")

        fig = px.line(
            filtered,
            x="date",
            y="equity",
            title="Strategy Equity Over Time"
        )

        st.plotly_chart(fig, use_container_width=True)

    # PRICE CHART
    if "price" in filtered.columns:
        st.subheader("ETH Price History")

        fig = px.line(
            filtered,
            x="date",
            y="price",
            title="Ethereum Historical Price"
        )

        st.plotly_chart(fig, use_container_width=True)

    # TRADE HISTORY
    st.header("📊 Trade History")

    if not trades.empty:
        st.dataframe(
            trades,
            use_container_width=True
        )

        if "profit_loss" in trades.columns:
            total_pnl = pd.to_numeric(
                trades["profit_loss"], errors="coerce"
            ).sum()

            st.metric(
                "Total Trade P/L",
                f"${total_pnl:,.2f}"
            )
    else:
        st.info("No trades available.")

    
# =================================
# ADVANCED RISK ANALYTICS
# =================================

st.header("⚠️ Advanced Risk Analytics")

if "equity" in comparison.columns:

    equity = pd.to_numeric(
        comparison["equity"],
        errors="coerce"
    ).dropna()

    if len(equity) > 1:

        returns = equity.pct_change().dropna()

        # Risk-free rate assumption
        risk_free_rate = 0.02
        daily_risk_free = risk_free_rate / 365

        # Sharpe Ratio
        excess_returns = returns - daily_risk_free

        sharpe = (
            excess_returns.mean() /
            returns.std() * np.sqrt(365)
            if returns.std() > 0 else 0
        )

        # Sortino Ratio
        downside_returns = returns[returns < daily_risk_free]

        downside_deviation = (
            np.sqrt(
                np.mean(
                    (downside_returns - daily_risk_free) ** 2
                )
            )
            if len(downside_returns) > 0 else 0
        )

        sortino = (
            (returns.mean() - daily_risk_free) /
            downside_deviation * np.sqrt(365)
            if downside_deviation > 0 else 0
        )

        # Maximum Drawdown
        running_max = equity.cummax()

        drawdown = (
            equity - running_max
        ) / running_max

        max_drawdown = drawdown.min() * 100

        # Annualized Volatility
        volatility = returns.std() * np.sqrt(365) * 100

        # Total Return
        total_return = (
            (equity.iloc[-1] / equity.iloc[0]) - 1
        ) * 100

        # Display metrics
        col1, col2, col3 = st.columns(3)

        col1.metric("Sharpe Ratio", f"{sharpe:.3f}")
        col2.metric("Sortino Ratio", f"{sortino:.3f}")
        col3.metric("Maximum Drawdown", f"{max_drawdown:.2f}%")

        col4, col5, col6 = st.columns(3)

        col4.metric("Annualized Volatility", f"{volatility:.2f}%")
        col5.metric("Total Return", f"{total_return:.2f}%")
        
        if not trades.empty and "profit_loss" in trades.columns:

            pnl = pd.to_numeric(
                trades["profit_loss"],
                errors="coerce"
            ).dropna()

            winning = pnl[pnl > 0]
            losing = pnl[pnl < 0]

            win_rate = (
                len(winning) / len(pnl) * 100
                if len(pnl) else 0
            )

            profit_factor = (
                winning.sum() / abs(losing.sum())
                if losing.sum() != 0 else np.nan
            )

            col6.metric("Win Rate", f"{win_rate:.2f}%")

            st.metric(
                "Profit Factor",
                f"{profit_factor:.3f}"
                if pd.notna(profit_factor)
                else "Undefined"
            )

        # Drawdown chart
        fig = px.area(
            x=comparison.loc[equity.index, "date"],
            y=drawdown * 100,
            title="Portfolio Drawdown (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("Insufficient equity data for risk analysis.")
