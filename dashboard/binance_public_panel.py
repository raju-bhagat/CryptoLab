
import streamlit as st
import pandas as pd
import requests
import plotly.express as px


def render_binance_public_panel(project_root):

    st.header("Binance Public Market Dashboard")

    BASE_URL = "https://api.binance.com/api/v3"

    try:
        # ETH/USDT 24-hour ticker
        response = requests.get(
            f"{BASE_URL}/ticker/24hr",
            params={"symbol": "ETHUSDT"},
            timeout=10
        )
        response.raise_for_status()
        ticker = response.json()

        price = float(ticker["lastPrice"])
        change = float(ticker["priceChangePercent"])
        volume = float(ticker["volume"])

        col1, col2, col3 = st.columns(3)

        col1.metric("ETH/USDT Price", f"${price:,.2f}")
        col2.metric("24h Change", f"{change:.2f}%")
        col3.metric("24h Volume", f"{volume:,.2f} ETH")

        st.divider()

        # Fetch hourly candles
        response = requests.get(
            f"{BASE_URL}/klines",
            params={
                "symbol": "ETHUSDT",
                "interval": "1h",
                "limit": 100
            },
            timeout=10
        )
        response.raise_for_status()

        data = response.json()

        columns = [
            "time", "open", "high", "low", "close",
            "volume", "close_time", "quote_volume",
            "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"
        ]

        df = pd.DataFrame(data, columns=columns)

        df["time"] = pd.to_datetime(df["time"], unit="ms")

        for column in ["open", "high", "low", "close", "volume"]:
            df[column] = pd.to_numeric(df[column])

        st.subheader("ETH/USDT Hourly Price Chart")

        fig = px.line(
            df,
            x="time",
            y="close",
            title="ETH/USDT - Last 100 Hours"
        )

        fig.update_layout(
            xaxis_title="Time",
            yaxis_title="Price (USDT)",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recent Market Data")

        st.dataframe(
            df[["time", "open", "high", "low", "close", "volume"]].tail(20),
            use_container_width=True
        )

    except requests.RequestException as e:
        st.error(f"Binance API connection error: {e}")

    except (KeyError, ValueError, TypeError) as e:
        st.error(f"Market data processing error: {e}")
