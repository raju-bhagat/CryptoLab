
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

# --------------------------------------------------
# DASHBOARD IMPORTS
# --------------------------------------------------

from binance_public_panel import render_binance_public_panel
from alerts.live_dashboard_panel import render_live_eth_panel
from alerts.market_alert_panel import render_market_alert_panel

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CryptoLab Dashboard",
    page_icon="📈",
    layout="wide"
)

# PAGE CONFIGURATION
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(145deg, #080d19 0%, #101a2b 55%, #080d19 100%);
        color: #e5e7eb;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #101827;
        border-right: 1px solid #263449;
    }

    h1 {
        color: #60a5fa !important;
        font-weight: 800 !important;
    }

    h2, h3 {
        color: #dbeafe !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #17243a, #111c2e);
        border: 1px solid #293c57;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.2);
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #60a5fa !important;
        font-weight: 800;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #293c57;
        border-radius: 12px;
        overflow: hidden;
    }

    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #0891b2);
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        padding: 10px 20px;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #0e7490);
        border: none;
        color: white;
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    hr {
        border-color: #293c57;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }
</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SUMMARY_FILE = DATA_DIR / "strategy_summary.csv"
COMPARISON_FILE = DATA_DIR / "strategy_comparison.csv"
TRADES_FILE = DATA_DIR / "eth_trades.csv"
AI_FILE = DATA_DIR / "ai_prediction.csv"

st.title("🚀 CryptoLab")

# =================================
# AI ACCURACY TRACKER
# =================================

st.header("🧠 AI Prediction Accuracy")

ACCURACY_FILE = DATA_DIR / "ai_accuracy_summary.csv"
EVALUATED_FILE = DATA_DIR / "ai_evaluated_predictions.csv"

if ACCURACY_FILE.exists():

    accuracy_data = pd.read_csv(ACCURACY_FILE)

    if not accuracy_data.empty:

        result = accuracy_data.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "AI Accuracy",
            f"{result['accuracy_pct']:.2f}%"
        )

        col2.metric(
            "Correct Predictions",
            int(result["correct_predictions"])
        )

        col3.metric(
            "Incorrect Predictions",
            int(result["incorrect_predictions"])
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "UP Precision",
            f"{result['up_precision_pct']:.2f}%"
        )

        col5.metric(
            "DOWN Precision",
            f"{result['down_precision_pct']:.2f}%"
        )

        col6.metric(
            "Majority Baseline",
            f"{result['majority_baseline_pct']:.2f}%"
        )

if EVALUATED_FILE.exists():

    history = pd.read_csv(EVALUATED_FILE)

    if not history.empty:

        history["date"] = pd.to_datetime(
            history["date"], utc=True
        )

        history = history.sort_values("date").copy()

        history["cumulative_accuracy"] = (
            history["correct"].astype(int).expanding().mean() * 100
        )

        st.subheader("Historical AI Accuracy")

        fig = px.line(
            history,
            x="date",
            y="cumulative_accuracy",
            title="Cumulative Prediction Accuracy (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Prediction Evaluation History")

        st.dataframe(
            history,
            use_container_width=True
        )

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

except FileNotFoundError as e:
    st.error(f"Required data file not found: {e}")

except Exception as e:
    st.error(f"Dashboard error: {e}")

# ==========================================
# CRYPTOLAB V4.2 - VIRTUAL PAPER TRADING
# ==========================================

from training.paper_trader import (
    get_portfolio,
    execute_order,
    get_trade_history,
    get_equity_history,
    reset_portfolio
)

st.divider()
st.title("Virtual Paper Trading")
st.caption(
    "Educational simulator only. All balances and orders are virtual. "
    "No real exchange transactions are performed."
)

try:
    portfolio = get_portfolio()

    # PORTFOLIO METRICS
    st.subheader("Virtual Portfolio")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Portfolio Value",
        f"${portfolio['portfolio_value']:,.2f}"
    )

    col2.metric(
        "Available Cash",
        f"${portfolio['cash']:,.2f}"
    )

    col3.metric(
        "ETH Holdings",
        f"{portfolio['eth_quantity']:.6f} ETH"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "ETH Market Price",
        f"${portfolio['eth_price']:,.2f}"
    )

    col5.metric(
        "Realized P/L",
        f"${portfolio['realized_pnl']:,.2f}"
    )

    col6.metric(
        "Unrealized P/L",
        f"${portfolio['unrealized_pnl']:,.2f}"
    )

    st.caption(
        f"Market data timestamp: {portfolio['market_timestamp']}"
    )

    # BUY AND SELL
    st.subheader("Virtual Order Simulator")

    buy_tab, sell_tab = st.tabs([
        "Virtual BUY",
        "Virtual SELL"
    ])

    with buy_tab:
        st.write(
            "Enter the virtual USD amount to spend. "
            "The engine enforces the 25% maximum portfolio allocation."
        )

        with st.form("paper_buy_form"):
            buy_amount = st.number_input(
                "Virtual USD amount",
                min_value=1.0,
                max_value=max(
                    1.0,
                    float(portfolio["cash"])
                ),
                value=min(
                    50.0,
                    max(1.0, float(portfolio["cash"]))
                ),
                step=10.0
            )

            buy_submit = st.form_submit_button(
                "Simulate BUY",
                type="primary"
            )

        if buy_submit:
            try:
                trade = execute_order("BUY", buy_amount)

                st.success("Virtual BUY completed.")

                st.write({
                    "Execution price": round(
                        trade["execution_price"], 4
                    ),
                    "ETH received": round(
                        trade["eth_quantity"], 8
                    ),
                    "Fee": round(trade["fee_usd"], 4),
                    "Cash remaining": round(
                        trade["cash_after"], 2
                    )
                })

                st.rerun()

            except Exception as error:
                st.error(f"BUY failed: {error}")

    with sell_tab:
        st.write(
            "Enter the quantity of ETH to sell from "
            "your virtual holdings."
        )

        with st.form("paper_sell_form"):
            sell_amount = st.number_input(
                "ETH quantity",
                min_value=0.000001,
                max_value=max(
                    0.000001,
                    float(portfolio["eth_quantity"])
                ),
                value=max(
                    0.000001,
                    float(portfolio["eth_quantity"])
                ),
                step=0.001,
                format="%.6f"
            )

            sell_submit = st.form_submit_button(
                "Simulate SELL"
            )

        if sell_submit:
            try:
                trade = execute_order("SELL", sell_amount)

                st.success("Virtual SELL completed.")

                st.write({
                    "Execution price": round(
                        trade["execution_price"], 4
                    ),
                    "ETH sold": round(
                        trade["eth_quantity"], 8
                    ),
                    "Fee": round(trade["fee_usd"], 4),
                    "Cash remaining": round(
                        trade["cash_after"], 2
                    )
                })

                st.rerun()

            except Exception as error:
                st.error(f"SELL failed: {error}")

    # EQUITY HISTORY
    st.subheader("Virtual Portfolio Equity Curve")

    equity = get_equity_history()

    if not equity.empty:
        equity["timestamp"] = pd.to_datetime(
            equity["timestamp"], utc=True
        )

        fig = px.line(
            equity,
            x="timestamp",
            y="portfolio_value",
            title="Virtual Portfolio Value (USD)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    else:
        st.info(
            "No virtual portfolio history yet. "
            "Your first simulated order will create a record."
        )

    # TRADE HISTORY
    st.subheader("Virtual Trade History")

    trades = get_trade_history()

    if not trades.empty:
        st.dataframe(
            trades.sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True
        )
    else:
        st.info("No virtual trades have been recorded.")

    # RESET ACCOUNT
    st.divider()
    st.subheader("Reset Virtual Account")

    confirm_reset = st.checkbox(
        "I understand that resetting deletes virtual trade history."
    )

    if st.button(
        "Reset Virtual Portfolio",
        disabled=not confirm_reset
    ):
        reset_portfolio()
        st.success("Virtual portfolio reset to $1,000.")
        st.rerun()

except Exception as error:
    st.error(f"Paper trading dashboard error: {error}")

# ============================================================
# CRYPTOLAB v4.3 - AI PREDICTION PERFORMANCE MONITOR
# ============================================================

st.divider()
st.title("CryptoLab v4.3 - AI Prediction Performance Monitor")

st.caption(
    "Educational model evaluation. Historical results do not "
    "guarantee future prediction accuracy."
)

try:
    from pathlib import Path

    DATA_DIR = Path(__file__).resolve().parent.parent / "data"

    evaluated_file = DATA_DIR / "ai_evaluated_predictions.csv"
    test_file = DATA_DIR / "ai_test_predictions.csv"
    prediction_file = DATA_DIR / "ai_prediction.csv"
    validation_file = DATA_DIR / "ai_model_validation.csv"

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    if not evaluated_file.exists():
        st.warning("ai_evaluated_predictions.csv was not found.")
        evaluated = pd.DataFrame()
    else:
        evaluated = pd.read_csv(evaluated_file)

    if not test_file.exists():
        test_data = pd.DataFrame()
    else:
        test_data = pd.read_csv(test_file)

    if not prediction_file.exists():
        latest_prediction = pd.DataFrame()
    else:
        latest_prediction = pd.read_csv(prediction_file)

    if not validation_file.exists():
        validation = pd.DataFrame()
    else:
        validation = pd.read_csv(validation_file)

    # --------------------------------------------------------
    # CURRENT AI PREDICTION
    # --------------------------------------------------------

    st.subheader("Latest AI Prediction")

    if not latest_prediction.empty:
        prediction = latest_prediction.iloc[-1]

        direction = str(
            prediction["predicted_direction"]
        ).upper()

        up_probability = float(
            prediction["up_probability_pct"]
        )

        down_probability = float(
            prediction["down_probability_pct"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "ETH Price (USD)",
            f"${float(prediction['latest_price_usd']):,.2f}"
        )

        col2.metric(
            "Predicted Direction",
            direction
        )

        col3.metric(
            "Model",
            str(prediction["model"])
        )

        probability_data = pd.DataFrame({
            "Direction": ["UP", "DOWN"],
            "Probability (%)": [
                up_probability,
                down_probability
            ]
        })

        fig = px.bar(
            probability_data,
            x="Direction",
            y="Probability (%)",
            title="Latest Prediction Probability",
            text_auto=".2f"
        )

        fig.update_yaxes(range=[0, 100])

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            f"Prediction timestamp: {prediction.get('data_date', prediction.get('prediction_timestamp', 'N/A'))}"
        )
    else:
        st.info("No current AI prediction available.")

    st.divider()

    # --------------------------------------------------------
    # EVALUATED PREDICTION METRICS
    # --------------------------------------------------------

    st.subheader("Historical Prediction Performance")

    if not evaluated.empty:

        required = {
            "actual_direction",
            "predicted_direction",
            "date"
        }

        if not required.issubset(evaluated.columns):
            st.error(
                "The evaluated predictions file has unexpected columns."
            )
        else:
            evaluated["actual_direction"] = (
                evaluated["actual_direction"].astype(str).str.upper()
            )

            evaluated["predicted_direction"] = (
                evaluated["predicted_direction"].astype(str).str.upper()
            )

            evaluated["date"] = pd.to_datetime(
                evaluated["date"],
                utc=True,
                errors="coerce"
            )

            evaluated = evaluated.dropna(
                subset=["date"]
            ).sort_values("date").copy()

            evaluated["correct"] = (
                evaluated["actual_direction"]
                == evaluated["predicted_direction"]
            )

            total = len(evaluated)
            correct = int(evaluated["correct"].sum())
            incorrect = total - correct

            accuracy = (
                correct / total * 100
                if total else 0
            )

            up_actual = (
                evaluated["actual_direction"] == "UP"
            )

            down_actual = (
                evaluated["actual_direction"] == "DOWN"
            )

            up_predicted = (
                evaluated["predicted_direction"] == "UP"
            )

            down_predicted = (
                evaluated["predicted_direction"] == "DOWN"
            )

            tp = int((up_actual & up_predicted).sum())
            fp = int((down_actual & up_predicted).sum())
            fn = int((up_actual & down_predicted).sum())
            tn = int((down_actual & down_predicted).sum())

            up_precision = (
                tp / (tp + fp) * 100
                if tp + fp else 0
            )

            down_precision = (
                tn / (tn + fn) * 100
                if tn + fn else 0
            )

            up_recall = (
                tp / (tp + fn) * 100
                if tp + fn else 0
            )

            down_recall = (
                tn / (tn + fp) * 100
                if tn + fp else 0
            )

            f1 = (
                2 * up_precision * up_recall
                / (up_precision + up_recall)
                if up_precision + up_recall else 0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Predictions",
                total
            )

            col2.metric(
                "Correct",
                correct
            )

            col3.metric(
                "Incorrect",
                incorrect
            )

            col4.metric(
                "Accuracy",
                f"{accuracy:.2f}%"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "UP Precision",
                f"{up_precision:.2f}%"
            )

            col2.metric(
                "DOWN Precision",
                f"{down_precision:.2f}%"
            )

            col3.metric(
                "UP Recall",
                f"{up_recall:.2f}%"
            )

            st.caption(
                f"DOWN recall: {down_recall:.2f}% | "
                f"UP F1 score: {f1:.2f}%"
            )

            # ------------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------------

            st.subheader("Confusion Matrix")

            confusion = pd.DataFrame(
                [
                    [tp, fn],
                    [fp, tn]
                ],
                index=["Actual UP", "Actual DOWN"],
                columns=["Predicted UP", "Predicted DOWN"]
            )

            st.dataframe(
                confusion,
                use_container_width=True
            )

            st.caption(
                "Rows represent actual directions. "
                "Columns represent predicted directions."
            )

            # ------------------------------------------------
            # CORRECT VS INCORRECT
            # ------------------------------------------------

            st.subheader("Correct vs Incorrect Predictions")

            result_counts = pd.DataFrame({
                "Result": ["Correct", "Incorrect"],
                "Count": [correct, incorrect]
            })

            fig = px.pie(
                result_counts,
                names="Result",
                values="Count",
                title="Prediction Results",
                hole=0.45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # ACCURACY OVER TIME
            # ------------------------------------------------

            st.subheader("Rolling Accuracy")

            evaluated["correct_numeric"] = (
                evaluated["correct"].astype(int)
            )

            evaluated["rolling_accuracy"] = (
                evaluated["correct_numeric"]
                .rolling(window=10, min_periods=1)
                .mean() * 100
            )

            fig = px.line(
                evaluated,
                x="date",
                y="rolling_accuracy",
                title="Rolling Accuracy (Last 10 Predictions)",
                labels={
                    "date": "Prediction Date",
                    "rolling_accuracy": "Accuracy (%)"
                }
            )

            fig.update_yaxes(range=[0, 100])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # ACTUAL VS PREDICTED DIRECTIONS
            # ------------------------------------------------

            st.subheader("Actual vs Predicted Directions")

            direction_counts = pd.DataFrame({
                "Actual": evaluated[
                    "actual_direction"
                ].value_counts(),

                "Predicted": evaluated[
                    "predicted_direction"
                ].value_counts()
            }).fillna(0).reset_index()

            direction_counts = direction_counts.rename(
                columns={"index": "Direction"}
            )

            if "actual_direction" in direction_counts.columns:
                direction_counts = direction_counts.rename(
                    columns={"actual_direction": "Direction"}
                )

            fig = px.bar(
                direction_counts,
                x="Direction",
                y=["Actual", "Predicted"],
                barmode="group",
                title="Actual vs Predicted Direction Counts"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # EVALUATED PREDICTION HISTORY
            # ------------------------------------------------

            st.subheader("Prediction History")

            history_display = evaluated.copy()

            history_display["date"] = (
                history_display["date"].astype(str)
            )

            st.dataframe(
                history_display.sort_values(
                    "date",
                    ascending=False
                ),
                use_container_width=True
            )

    else:
        st.warning(
            "No evaluated predictions are available yet."
        )

    st.divider()

    # --------------------------------------------------------
    # HOLDOUT TEST PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Frozen Holdout Test Results")

    if not test_data.empty:

        test_required = {
            "actual_direction",
            "predicted_direction",
            "baseline_direction"
        }

        if test_required.issubset(test_data.columns):

            actual = test_data[
                "actual_direction"
            ].astype(str).str.upper()

            predicted = test_data[
                "predicted_direction"
            ].astype(str).str.upper()

            baseline = test_data[
                "baseline_direction"
            ].astype(str).str.upper()

            model_accuracy = (
                (actual == predicted).mean() * 100
            )

            baseline_accuracy = (
                (actual == baseline).mean() * 100
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Test Samples",
                len(test_data)
            )

            col2.metric(
                "Model Accuracy",
                f"{model_accuracy:.2f}%"
            )

            col3.metric(
                "Baseline Accuracy",
                f"{baseline_accuracy:.2f}%"
            )

            comparison = pd.DataFrame({
                "Model": [
                    "Random Forest",
                    "Majority Baseline"
                ],
                "Accuracy (%)": [
                    model_accuracy,
                    baseline_accuracy
                ]
            })

            fig = px.bar(
                comparison,
                x="Model",
                y="Accuracy (%)",
                title="Holdout Model vs Baseline"
            )

            fig.update_yaxes(range=[0, 100])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            difference = (
                model_accuracy - baseline_accuracy
            )

            st.write(
                f"Accuracy difference: {difference:+.2f} "
                "percentage points."
            )

            st.caption(
                "This is a separate 50-sample holdout evaluation. "
                "Do not combine it with the 68-record historical "
                "evaluation above."
            )

        else:
            st.warning(
                "Holdout test file has unexpected columns."
            )

    else:
        st.info("No holdout test predictions found.")

    st.divider()

    # --------------------------------------------------------
    # MODEL VALIDATION COMPARISON
    # --------------------------------------------------------

    st.subheader("Model Validation Comparison")

    if not validation.empty:

        required_columns = {
            "model",
            "accuracy_pct",
            "balanced_accuracy_pct",
            "f1_score_pct"
        }

        if required_columns.issubset(validation.columns):

            display_columns = [
                "model",
                "total_samples",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "precision_pct",
                "recall_pct",
                "f1_score_pct",
                "specificity_pct"
            ]

            available_columns = [
                column
                for column in display_columns
                if column in validation.columns
            ]

            st.dataframe(
                validation[available_columns],
                use_container_width=True
            )

        else:
            st.warning(
                "Model validation file has unexpected columns."
            )

    else:
        st.info("No model validation records found.")

except Exception as error:
    st.error(
        f"AI Performance Monitor error: {error}"
    )
# ================= CRYPTOLAB V5.0 PREDICTION MONITOR =================
V5_HISTORY_FILE = DATA_DIR / "ai_prediction_history_v5.csv"
V5_METRICS_FILE = DATA_DIR / "ai_prediction_daily_metrics_v5.csv"

st.header("🧠 CryptoLab V5.0 — Next-Calendar-Day Prediction Monitor")

if V5_HISTORY_FILE.exists():
    v5 = pd.read_csv(V5_HISTORY_FILE)
    if not v5.empty:
        resolved = v5[v5["status"] == "RESOLVED"].copy()
        pending_count = int((v5["status"] == "PENDING").sum())

        if not resolved.empty:
            resolved["correct_bool"] = (
                resolved["correct"].astype(str).str.lower() == "true"
            )
            resolved["prediction_date"] = pd.to_datetime(
                resolved["prediction_date"], utc=True, errors="coerce"
            )
            resolved["target_date"] = pd.to_datetime(
                resolved["target_date"], utc=True, errors="coerce"
            )
            total = len(resolved)
            accuracy = resolved["correct_bool"].mean() * 100
            up_rows = resolved[resolved["predicted_direction"] == "UP"]
            down_rows = resolved[resolved["predicted_direction"] == "DOWN"]
            up_precision = (
                (up_rows["actual_direction"] == "UP").mean() * 100
                if len(up_rows) else 0
            )
            down_precision = (
                (down_rows["actual_direction"] == "DOWN").mean() * 100
                if len(down_rows) else 0
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Resolved forecasts", total)
            c2.metric("Overall accuracy", f"{accuracy:.2f}%")
            c3.metric("UP precision", f"{up_precision:.2f}%")
            c4.metric("DOWN precision", f"{down_precision:.2f}%")
        else:
            st.info("No V5.0 forecasts have reached their target calendar day yet.")

        st.metric("Pending forecasts", pending_count)

        if not resolved.empty:
            resolved = resolved.sort_values("target_date")
            resolved["cumulative_accuracy_pct"] = (
                resolved["correct_bool"].expanding().mean() * 100
            )
            fig_v5 = px.line(
                resolved, x="target_date", y="cumulative_accuracy_pct",
                title="V5.0 Cumulative Accuracy (%)"
            )
            st.plotly_chart(fig_v5, use_container_width=True)

            # Confusion matrix: rows = actual, columns = predicted.
            labels = ["DOWN", "UP"]
            cm = pd.crosstab(
                resolved["actual_direction"],
                resolved["predicted_direction"]
            ).reindex(index=labels, columns=labels, fill_value=0)
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="auto",
                x=["Predicted DOWN", "Predicted UP"],
                y=["Actual DOWN", "Actual UP"],
                title="V5.0 Confusion Matrix"
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("V5.0 Permanent Prediction History")
        st.dataframe(v5.sort_values("prediction_timestamp", ascending=False),
                     use_container_width=True)
else:
    st.info("V5.0 history is not created yet. Run the V5.0 predictor and tracker.")
# ================= END V5.0 PREDICTION MONITOR =================
st.divider()

render_market_alert_panel(PROJECT_ROOT)
st.divider()

render_live_eth_panel(PROJECT_ROOT)
st.title("CryptoLab Dashboard")

st.divider()

render_binance_public_panel(PROJECT_ROOT)

st.divider()

render_live_eth_panel(PROJECT_ROOT)
st.divider()
