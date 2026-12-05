from pathlib import Path

import pandas as pd
import streamlit as st

from .market_monitor import scan_market


def render_market_alert_panel(project_root: str | Path) -> None:
    """Render a dashboard-only ETH alert panel with a 30-second refresh."""
    project_root = Path(project_root)

    @st.fragment(run_every="30s")
    def _render():
        st.subheader("ETH Market Alerts")
        try:
            result = scan_market(project_root / "data")
        except (FileNotFoundError, pd.errors.ParserError, OSError) as exc:
            st.error(f"Market alert monitor: {exc}")
            return

        latest = result["latest"]
        if not latest:
            st.info(result["message"])
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ETH price", f"${latest['price_usd']:,.2f}")
        c2.metric("EMA 9", f"${latest['ema_9']:,.2f}")
        c3.metric("EMA 20", f"${latest['ema_20']:,.2f}")
        rsi = latest.get("rsi")
        c4.metric("RSI 14", f"{rsi:.1f}" if rsi is not None else "N/A")

        st.caption(
            f"Status: {result['status']} · Source: {result['source']} · "
            f"Latest observation: {pd.Timestamp(latest['date']).strftime('%Y-%m-%d %H:%M UTC')}"
        )

        if result["new_alerts"]:
            st.warning(f"{len(result['new_alerts'])} new ETH alert(s)")
            for alert in result["new_alerts"]:
                st.write(
                    f"**{alert['severity']} · {alert['direction']} · {alert['alert_type']}** — "
                    f"{alert['message']} ( ${alert['price_usd']:,.2f} )"
                )
        else:
            st.success("No new alert events on the latest observation.")

        st.markdown("**Recent alert history**")
        history = result["recent_alerts"]
        if history.empty:
            st.info("No alerts recorded yet. Alerts appear when a monitored condition is detected.")
        else:
            display_cols = [
                "timestamp_utc", "alert_type", "direction", "severity",
                "price_usd", "message",
            ]
            st.dataframe(history[display_cols], use_container_width=True, hide_index=True)

    _render()
