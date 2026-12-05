from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import hashlib

import pandas as pd


SYMBOL = "ETH/USDT"
ALERT_COLUMNS = [
    "timestamp_utc", "candle_date", "symbol", "alert_type",
    "direction", "severity", "price_usd", "message", "fingerprint",
]


def _load_market_data(data_dir: Path) -> tuple[pd.DataFrame, str]:
    """Prefer analyzed data; fall back to raw prices."""
    candidates = [
        (data_dir / "eth_analysis.csv", "eth_analysis.csv"),
        (data_dir / "eth_prices.csv", "eth_prices.csv"),
    ]
    for path, label in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if {"date", "price_usd"}.issubset(df.columns):
                df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
                df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
                df = (
                    df.dropna(subset=["date", "price_usd"])
                      .sort_values("date")
                      .drop_duplicates(subset=["date"], keep="last")
                      .reset_index(drop=True)
                )
                if not df.empty:
                    return df, label
    raise FileNotFoundError(
        "No usable ETH data found. Expected data/eth_analysis.csv or data/eth_prices.csv "
        "with date and price_usd columns."
    )


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, float('nan'))
    result = 100 - (100 / (1 + rs))
    return result.fillna(100).where(loss.eq(0), result)


def _fingerprint(candle_date: str, alert_type: str, direction: str) -> str:
    raw = f"{SYMBOL}|{candle_date}|{alert_type}|{direction}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _build_alert(candle_date, alert_type, direction, severity, price, message):
    date_text = pd.Timestamp(candle_date).isoformat()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candle_date": date_text,
        "symbol": SYMBOL,
        "alert_type": alert_type,
        "direction": direction,
        "severity": severity,
        "price_usd": round(float(price), 2),
        "message": message,
        "fingerprint": _fingerprint(date_text, alert_type, direction),
    }


def scan_market(data_dir: str | Path) -> dict:
    """
    Analyze the latest available ETH candle and append only new alert events.
    This is an alerting/monitoring tool, not an order execution system.
    """
    data_dir = Path(data_dir)
    alert_file = data_dir / "market_alerts.csv"
    df, source = _load_market_data(data_dir)

    if len(df) < 2:
        return {
            "status": "WAITING", "source": source, "latest": df.iloc[-1].to_dict(),
            "new_alerts": [], "recent_alerts": pd.DataFrame(columns=ALERT_COLUMNS),
            "message": "At least two price observations are required.",
        }

    close = df["price_usd"].astype(float)
    df["ema_9"] = close.ewm(span=9, adjust=False).mean()
    df["ema_20"] = close.ewm(span=20, adjust=False).mean()
    if "rsi_14" in df.columns:
        df["rsi_value"] = pd.to_numeric(df["rsi_14"], errors="coerce")
    else:
        df["rsi_value"] = _rsi(close)

    latest = df.iloc[-1]
    previous = df.iloc[-2]
    price = float(latest["price_usd"])
    candle_date = latest["date"]
    alerts = []

    # EMA 9/20 crossover: compare the latest candle with the preceding candle.
    if previous["ema_9"] <= previous["ema_20"] and latest["ema_9"] > latest["ema_20"]:
        alerts.append(_build_alert(candle_date, "EMA_CROSSOVER", "BULLISH", "MEDIUM", price,
                                   "EMA 9 crossed above EMA 20."))
    elif previous["ema_9"] >= previous["ema_20"] and latest["ema_9"] < latest["ema_20"]:
        alerts.append(_build_alert(candle_date, "EMA_CROSSOVER", "BEARISH", "MEDIUM", price,
                                   "EMA 9 crossed below EMA 20."))

    # RSI threshold crossings.
    prev_rsi, curr_rsi = previous["rsi_value"], latest["rsi_value"]
    if pd.notna(prev_rsi) and pd.notna(curr_rsi):
        if prev_rsi >= 30 and curr_rsi < 30:
            alerts.append(_build_alert(candle_date, "RSI_OVERSOLD", "WATCH", "LOW", price,
                                       f"RSI moved below 30 (current: {curr_rsi:.1f})."))
        elif prev_rsi <= 70 and curr_rsi > 70:
            alerts.append(_build_alert(candle_date, "RSI_OVERBOUGHT", "WATCH", "LOW", price,
                                       f"RSI moved above 70 (current: {curr_rsi:.1f})."))

    # Volume spike: latest volume compared with the previous 20 observations.
    if "volume_usd" in df.columns and len(df) >= 21:
        volume = pd.to_numeric(df["volume_usd"], errors="coerce")
        baseline = volume.iloc[-21:-1].mean()
        current_volume = volume.iloc[-1]
        if pd.notna(baseline) and baseline > 0 and pd.notna(current_volume):
            ratio = current_volume / baseline
            if ratio >= 1.5:
                direction = "BULLISH" if price >= float(previous["price_usd"]) else "BEARISH"
                alerts.append(_build_alert(
                    candle_date, "VOLUME_SPIKE", direction, "MEDIUM", price,
                    f"Volume is {ratio:.2f}x the previous 20-observation average."
                ))

    # 20-observation closing-price breakout/breakdown (not intraday high/low).
    if len(df) >= 21:
        prior_closes = close.iloc[-21:-1]
        if price > float(prior_closes.max()):
            alerts.append(_build_alert(candle_date, "CLOSE_BREAKOUT", "BULLISH", "MEDIUM", price,
                                       "Price closed above the previous 20 observations."))
        elif price < float(prior_closes.min()):
            alerts.append(_build_alert(candle_date, "CLOSE_BREAKDOWN", "BEARISH", "MEDIUM", price,
                                       "Price closed below the previous 20 observations."))

    # Significant move versus previous recorded observation.
    previous_price = float(previous["price_usd"])
    change_pct = ((price / previous_price) - 1) * 100 if previous_price else 0
    if abs(change_pct) >= 2:
        direction = "BULLISH" if change_pct > 0 else "BEARISH"
        alerts.append(_build_alert(candle_date, "PRICE_MOVE", direction, "HIGH", price,
                                   f"ETH moved {change_pct:+.2f}% versus the previous observation."))

    existing = set()
    if alert_file.exists():
        try:
            old = pd.read_csv(alert_file, usecols=["fingerprint"])
            existing = set(old["fingerprint"].dropna().astype(str))
        except (ValueError, pd.errors.EmptyDataError):
            existing = set()

    new_alerts = [a for a in alerts if a["fingerprint"] not in existing]
    if new_alerts:
        out = pd.DataFrame(new_alerts, columns=ALERT_COLUMNS)
        out.to_csv(alert_file, mode="a", header=not alert_file.exists(), index=False)

    if alert_file.exists():
        recent = pd.read_csv(alert_file)
        if not recent.empty:
            recent = recent.tail(100).iloc[::-1].reset_index(drop=True)
    else:
        recent = pd.DataFrame(columns=ALERT_COLUMNS)

    latest_values = {
        "date": latest["date"],
        "price_usd": price,
        "ema_9": float(latest["ema_9"]),
        "ema_20": float(latest["ema_20"]),
        "rsi": float(latest["rsi_value"]) if pd.notna(latest["rsi_value"]) else None,
        "change_pct": change_pct,
        "volume_usd": float(latest["volume_usd"]) if "volume_usd" in df.columns and pd.notna(latest["volume_usd"]) else None,
    }
    return {
        "status": "MONITORING",
        "source": source,
        "latest": latest_values,
        "new_alerts": new_alerts,
        "recent_alerts": recent,
        "message": "Monitoring latest available ETH observation.",
    }
