from pathlib import Path

import pandas as pd
import streamlit as st

from .market_monitor import scan_market


def render_live_eth_panel(project_root: str | Path) -> None:
    """Render a live-refreshing ETH market overview."""

    project_root = Path(project_root)

    @st.fragment(run_every="30s")
    def _render():
        st.subheader("Live ETH Market Dashboard")

        try:
            result = scan_market(project_root / "data")
        except (FileNotFoundError, pd.errors.ParserError, OSError) as exc:
            st.error(f"ETH market data unavailable: {exc}")
            return
        except Exception as exc:
            st.error(f"Live ETH panel error: {exc}")
            return

        latest = result.get("latest")

        if not latest:
            st.warning(result.get("message", "Waiting for ETH market data."))
            return

        price = latest.get("price_usd", 0)
        ema9 = latest.get("ema_9", 0)
        ema20 = latest.get("ema_20", 0)
        rsi = latest.get("rsi")
        change = latest.get("change_pct", 0)
        volume = latest.get("volume_usd")

        # Market trend classification
        if ema9 > ema20:
            trend = "BULLISH"
        elif ema9 < ema20:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"

        # Dashboard header
        st.caption(
            "ETH/USDT | Automatic refresh: 30 seconds | "
            f"Data source: {result.get('source', 'Unknown')}"
        )

        # Main market metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "ETH Price",
            f"${price:,.2f}",
            f"{change:+.2f}%"
        )

        c2.metric(
            "EMA 9",
            f"${ema9:,.2f}"
        )

        c3.metric(
            "EMA 20",
            f"${ema20:,.2f}"
        )

        c4.metric(
            "RSI 14",
            f"{rsi:.2f}" if rsi is not None else "N/A"
        )

        st.divider()

        # Trend and market information
        left, right = st.columns(2)

        with left:
            st.markdown("#### Market Trend")

            if trend == "BULLISH":
                st.success("BULLISH - EMA 9 above EMA 20")
            elif trend == "BEARISH":
                st.error("BEARISH - EMA 9 below EMA 20")
            else:
                st.info("NEUTRAL - EMAs are equal")

            st.metric("EMA Difference", f"${ema9 - ema20:,.2f}")

        with right:
            st.markdown("#### Market Statistics")

            if volume is not None:
                st.metric("Trading Volume", f"${volume:,.2f}")
            else:
                st.metric("Trading Volume", "N/A")

            if rsi is not None:
                if rsi >= 70:
                    st.warning("RSI: Above 70 - Overbought zone")
                elif rsi <= 30:
                    st.warning("RSI: Below 30 - Oversold zone")
                else:
                    st.info("RSI: Within normal range")

        st.divider()

        # Latest alert information
        st.markdown("#### Latest ETH Alert Events")

        alerts = result.get("new_alerts", [])

        if alerts:
            for alert in alerts:
                st.warning(
                    f"{alert['severity']} | "
                    f"{alert['direction']} | "
                    f"{alert['alert_type']} - "
                    f"{alert['message']}"
                )
        else:
            st.info("No new alert events detected.")

        st.caption(
            "Latest observation: "
            f"{pd.Timestamp(latest['date']).strftime('%Y-%m-%d %H:%M UTC')}"
        )

        st.caption(
            "Research dashboard only. Indicators are informational, "
            "not guaranteed trading signals."
        )

    _render()
