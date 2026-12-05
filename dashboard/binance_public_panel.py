
import streamlit as st
import pandas as pd
import requests
import plotly.express as px


BINANCE_URL = "https://api.binance.com/api/v3"
COINGECKO_URL = "https://api.coingecko.com/api/v3"


def get_binance_data():
    """Fetch ETH market data from Binance."""

    ticker_response = requests.get(
        f"{BINANCE_URL}/ticker/24hr",
        params={"symbol": "ETHUSDT"},
        timeout=12
    )
    ticker_response.raise_for_status()
    ticker = ticker_response.json()

    candle_response = requests.get(
        f"{BINANCE_URL}/klines",
        params={
            "symbol": "ETHUSDT",
            "interval": "1h",
            "limit": 100
        },
        timeout=12
    )
    candle_response.raise_for_status()

    columns = [
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]

    df = pd.DataFrame(
        candle_response.json(),
        columns=columns
    )

    df["time"] = pd.to_datetime(df["time"], unit="ms")

    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column])

    return {
        "source": "Binance",
        "price": float(ticker["lastPrice"]),
        "change": float(ticker["priceChangePercent"]),
        "volume": float(ticker["volume"]),
        "volume_label": "24h Volume (ETH)",
        "df": df
    }


def get_coingecko_data():
    """Fallback ETH market data from CoinGecko."""

    price_response = requests.get(
        f"{COINGECKO_URL}/simple/price",
        params={
            "ids": "ethereum",
            "vs_currencies": "usd",
            "include_24hr_change": "true",
            "include_24hr_vol": "true"
        },
        timeout=15
    )
    price_response.raise_for_status()

    market = price_response.json()["ethereum"]

    chart_response = requests.get(
        f"{COINGECKO_URL}/coins/ethereum/market_chart",
        params={
            "vs_currency": "usd",
            "days": "5",
            "interval": "hourly"
        },
        timeout=15
    )
    chart_response.raise_for_status()

    chart = chart_response.json()

    df = pd.DataFrame(
        chart["prices"],
        columns=["timestamp", "close"]
    )

    df["time"] = pd.to_datetime(
        df["timestamp"], unit="ms", utc=True
    )

    df["close"] = pd.to_numeric(df["close"])

    df["volume"] = 0.0
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)

    return {
        "source": "CoinGecko fallback",
        "price": float(market["usd"]),
        "change": float(market.get("usd_24h_change", 0)),
        "volume": float(market.get("usd_24h_vol", 0)),
        "volume_label": "24h Volume (USD)",
        "df": df
    }


def render_binance_public_panel(project_root):

    st.header("ETH Public Market Dashboard")

    market = None

    try:
        market = get_binance_data()

    except (requests.RequestException, ValueError, KeyError) as binance_error:

        st.warning(
            f"Binance unavailable. Trying CoinGecko fallback. "
            f"Reason: {binance_error}"
        )

        try:
            market = get_coingecko_data()

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError
        ) as fallback_error:

            st.error(
                f"Both market data providers are unavailable. "
                f"Binance: {binance_error}. "
                f"CoinGecko: {fallback_error}"
            )
            return

    st.success(f"Market data source: {market['source']}")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ETH Price (USD)",
        f"${market['price']:,.2f}"
    )

    col2.metric(
        "24h Change",
        f"{market['change']:.2f}%"
    )

    col3.metric(
        market["volume_label"],
        f"{market['volume']:,.2f}"
    )

    st.divider()

    df = market["df"]

    st.subheader("ETH Hourly Price Chart")

    fig = px.line(
        df,
        x="time",
        y="close",
        title=f"ETH/USD - {market['source']}"
    )

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Price (USD)",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Recent Market Data")

    st.dataframe(
        df[["time", "open", "high", "low", "close", "volume"]].tail(20),
        use_container_width=True
    )
