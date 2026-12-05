
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------
# CRYPTOLAB CONFIGURATION
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "eth_analysis.csv"

st.set_page_config(
    page_title="CryptoLab",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# DASHBOARD DESIGN
# --------------------------------

st.title("🚀 CryptoLab")
st.caption("Ethereum AI Research & Market Analytics")

st.sidebar.title("CryptoLab Navigation")
st.sidebar.write("ETH Research Dashboard")

# --------------------------------
# LOAD DATA
# --------------------------------

@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        return None

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    numeric_columns = [
        "price_usd",
        "volume_usd",
        "market_cap_usd",
        "sma_20",
        "sma_50",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_histogram",
        "volatility_20",
        "daily_return_pct"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.dropna(
        subset=["date", "price_usd"]
    )

    return df.sort_values("date")


df = load_data()

if df is None or df.empty:
    st.error(
        "ETH dataset not found or empty. "
        "Run the price collector and ETH analyzer first."
    )
    st.stop()

# --------------------------------
# SIDEBAR DATE FILTER
# --------------------------------

min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select research period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range

    filtered = df[
        (df["date"].dt.date >= start_date) &
        (df["date"].dt.date <= end_date)
    ].copy()
else:
    filtered = df.copy()

if filtered.empty:
    st.warning("No ETH records found for this period.")
    st.stop()

# --------------------------------
# MARKET OVERVIEW
# --------------------------------

latest = filtered.iloc[-1]

st.subheader("ETH Market Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "ETH Price",
    f"${latest['price_usd']:,.2f}",
    delta=(
        f"{latest['daily_return_pct']:.2f}%"
        if pd.notna(latest.get("daily_return_pct"))
        else None
    )
)

c2.metric(
    "RSI (14)",
    f"{latest['rsi_14']:.2f}"
    if pd.notna(latest.get("rsi_14"))
    else "N/A"
)

c3.metric(
    "SMA 20",
    f"${latest['sma_20']:,.2f}"
    if pd.notna(latest.get("sma_20"))
    else "N/A"
)

c4.metric(
    "SMA 50",
    f"${latest['sma_50']:,.2f}"
    if pd.notna(latest.get("sma_50"))
    else "N/A"
)

st.divider()

# --------------------------------
# ETH PRICE CHART
# --------------------------------

st.subheader("Ethereum Historical Price")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=filtered["date"],
        y=filtered["price_usd"],
        name="ETH Price",
        mode="lines"
    )
)

for column, name in [
    ("sma_20", "SMA 20"),
    ("sma_50", "SMA 50")
]:
    if column in filtered.columns:
        fig.add_trace(
            go.Scatter(
                x=filtered["date"],
                y=filtered[column],
                name=name,
                mode="lines"
            )
        )

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    hovermode="x unified",
    height=450,
    legend_title="Indicators"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# RSI CHART
# --------------------------------

st.subheader("Relative Strength Index")

if "rsi_14" in filtered.columns:

    rsi_fig = go.Figure()

    rsi_fig.add_trace(
        go.Scatter(
            x=filtered["date"],
            y=filtered["rsi_14"],
            name="RSI 14",
            mode="lines"
        )
    )

    rsi_fig.add_hline(
        y=70,
        line_dash="dash",
        annotation_text="70"
    )

    rsi_fig.add_hline(
        y=30,
        line_dash="dash",
        annotation_text="30"
    )

    rsi_fig.update_layout(
        height=300,
        yaxis_title="RSI",
        xaxis_title="Date"
    )

    st.plotly_chart(
        rsi_fig,
        use_container_width=True
    )

# --------------------------------
# MACD CHART
# --------------------------------

st.subheader("MACD Analysis")

if all(
    col in filtered.columns
    for col in ["macd", "macd_signal", "macd_histogram"]
):

    macd_fig = go.Figure()

    macd_fig.add_trace(
        go.Scatter(
            x=filtered["date"],
            y=filtered["macd"],
            name="MACD"
        )
    )

    macd_fig.add_trace(
        go.Scatter(
            x=filtered["date"],
            y=filtered["macd_signal"],
            name="Signal"
        )
    )

    macd_fig.update_layout(
        height=350,
        hovermode="x unified"
    )

    st.plotly_chart(
        macd_fig,
        use_container_width=True
    )

# --------------------------------
# VOLUME CHART
# --------------------------------

st.subheader("ETH Trading Volume")

if "volume_usd" in filtered.columns:

    volume_fig = go.Figure()

    volume_fig.add_trace(
        go.Bar(
            x=filtered["date"],
            y=filtered["volume_usd"],
            name="Volume"
        )
    )

    volume_fig.update_layout(
        height=300,
        yaxis_title="Volume (USD)"
    )

    st.plotly_chart(
        volume_fig,
        use_container_width=True
    )

# --------------------------------
# RAW DATA
# --------------------------------

st.subheader("Historical ETH Dataset")

with st.expander("View historical records"):

    st.dataframe(
        filtered.tail(100),
        use_container_width=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download ETH analysis CSV",
        data=csv,
        file_name="eth_analysis.csv",
        mime="text/csv"
    )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "CryptoLab | Educational market research "
    "| Historical data, not financial advice."
)
