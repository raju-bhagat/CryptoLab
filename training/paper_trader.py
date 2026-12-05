
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ==========================================
# CRYPTOLAB V4.2 - VIRTUAL PAPER TRADING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MARKET_FILE = DATA_DIR / "eth_analysis.csv"
STATE_FILE = DATA_DIR / "paper_portfolio.json"
TRADES_FILE = DATA_DIR / "paper_trades.csv"
EQUITY_FILE = DATA_DIR / "paper_equity.csv"

INITIAL_CASH = 1000.00
MAX_ALLOCATION = 0.25
FEE_RATE = 0.001
SLIPPAGE_RATE = 0.0005

TRADE_COLUMNS = [
    "timestamp", "market_timestamp", "side",
    "eth_price", "execution_price", "eth_quantity",
    "gross_usd", "fee_usd", "cash_change",
    "cash_after", "eth_after", "portfolio_value"
]

EQUITY_COLUMNS = [
    "timestamp", "cash", "eth_quantity",
    "eth_price", "eth_value", "portfolio_value",
    "realized_pnl", "unrealized_pnl"
]


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def initialize_files():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not STATE_FILE.exists():
        state = {
            "cash": INITIAL_CASH,
            "eth_quantity": 0.0,
            "realized_pnl": 0.0,
            "created_at": now_utc()
        }
        save_state(state)

    if not TRADES_FILE.exists():
        pd.DataFrame(columns=TRADE_COLUMNS).to_csv(
            TRADES_FILE, index=False
        )

    if not EQUITY_FILE.exists():
        pd.DataFrame(columns=EQUITY_COLUMNS).to_csv(
            EQUITY_FILE, index=False
        )


def save_state(state):
    temporary_file = STATE_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=4)

    temporary_file.replace(STATE_FILE)


def load_state():
    initialize_files()

    with open(STATE_FILE, "r", encoding="utf-8") as file:
        state = json.load(file)

    return state


def get_latest_price():
    if not MARKET_FILE.exists():
        raise FileNotFoundError("ETH market data not found.")

    df = pd.read_csv(MARKET_FILE)

    if df.empty or "price_usd" not in df.columns:
        raise ValueError("ETH market data is empty or invalid.")

    df["price_usd"] = pd.to_numeric(
        df["price_usd"], errors="coerce"
    )

    df = df.dropna(subset=["price_usd"])

    if df.empty:
        raise ValueError("No valid ETH price available.")

    latest = df.iloc[-1]
    price = float(latest["price_usd"])

    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid ETH market price.")

    return price, str(latest["date"])


def get_portfolio():
    state = load_state()
    price, market_timestamp = get_latest_price()

    cash = float(state["cash"])
    eth_quantity = float(state["eth_quantity"])

    eth_value = eth_quantity * price
    portfolio_value = cash + eth_value

    average_cost = (
        float(state.get("average_cost", 0.0))
    )

    unrealized_pnl = (
        eth_quantity * (price - average_cost)
        if eth_quantity > 0 else 0.0
    )

    return {
        "cash": cash,
        "eth_quantity": eth_quantity,
        "eth_price": price,
        "eth_value": eth_value,
        "portfolio_value": portfolio_value,
        "realized_pnl": float(state["realized_pnl"]),
        "unrealized_pnl": unrealized_pnl,
        "average_cost": average_cost,
        "market_timestamp": market_timestamp
    }


def record_equity():
    portfolio = get_portfolio()

    row = {
        "timestamp": now_utc(),
        "cash": portfolio["cash"],
        "eth_quantity": portfolio["eth_quantity"],
        "eth_price": portfolio["eth_price"],
        "eth_value": portfolio["eth_value"],
        "portfolio_value": portfolio["portfolio_value"],
        "realized_pnl": portfolio["realized_pnl"],
        "unrealized_pnl": portfolio["unrealized_pnl"]
    }

    history = pd.read_csv(EQUITY_FILE)

    history = pd.concat(
        [history, pd.DataFrame([row])],
        ignore_index=True
    )

    history.to_csv(EQUITY_FILE, index=False)

    return row


def execute_order(side, amount):
    initialize_files()

    side = str(side).upper()

    if side not in ("BUY", "SELL"):
        raise ValueError("Side must be BUY or SELL.")

    amount = float(amount)

    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("Order amount must be positive.")

    state = load_state()
    market_price, market_timestamp = get_latest_price()

    cash = float(state["cash"])
    holdings = float(state["eth_quantity"])
    average_cost = float(state.get("average_cost", 0.0))

    current_eth_value = holdings * market_price
    current_equity = cash + current_eth_value

    if current_equity <= 0:
        raise ValueError("Portfolio value must be positive.")

    if side == "BUY":

        # Maximum ETH position is 25% of portfolio equity.
        remaining_allocation = (
            current_equity * MAX_ALLOCATION
            - current_eth_value
        )

        execution_price = market_price * (
            1 + SLIPPAGE_RATE
        )

        maximum_gross = min(
            cash / (1 + FEE_RATE),
            remaining_allocation * execution_price / market_price
        )

        if maximum_gross <= 0:
            raise ValueError(
                "Maximum virtual ETH allocation reached."
            )

        gross_usd = min(amount, maximum_gross)

        fee = gross_usd * FEE_RATE
        total_cost = gross_usd + fee
        eth_quantity = gross_usd / execution_price

        if total_cost > cash + 1e-9:
            raise ValueError("Insufficient virtual cash.")

        new_holdings = holdings + eth_quantity

        new_average_cost = (
            (holdings * average_cost + total_cost)
            / new_holdings
        )

        cash_change = -total_cost
        cash -= total_cost
        holdings = new_holdings
        average_cost = new_average_cost

    else:

        # SELL amount is ETH quantity.
        if amount > holdings:
            raise ValueError(
                "Insufficient virtual ETH holdings."
            )

        execution_price = market_price * (
            1 - SLIPPAGE_RATE
        )

        eth_quantity = amount
        gross_usd = eth_quantity * execution_price
        fee = gross_usd * FEE_RATE
        proceeds = gross_usd - fee

        cost_basis = eth_quantity * average_cost

        realized_trade_pnl = proceeds - cost_basis

        state["realized_pnl"] = (
            float(state["realized_pnl"])
            + realized_trade_pnl
        )

        cash_change = proceeds
        cash += proceeds
        holdings -= eth_quantity

        if holdings < 1e-12:
            holdings = 0.0
            average_cost = 0.0

    state["cash"] = cash
    state["eth_quantity"] = holdings
    state["average_cost"] = average_cost
    state["updated_at"] = now_utc()

    save_state(state)

    portfolio_value = cash + holdings * market_price

    trade = {
        "timestamp": now_utc(),
        "market_timestamp": market_timestamp,
        "side": side,
        "eth_price": market_price,
        "execution_price": execution_price,
        "eth_quantity": eth_quantity,
        "gross_usd": gross_usd,
        "fee_usd": fee,
        "cash_change": cash_change,
        "cash_after": cash,
        "eth_after": holdings,
        "portfolio_value": portfolio_value
    }

    trades = pd.read_csv(TRADES_FILE)

    trades = pd.concat(
        [trades, pd.DataFrame([trade])],
        ignore_index=True
    )

    trades.to_csv(TRADES_FILE, index=False)

    record_equity()

    return trade


def get_trade_history():
    initialize_files()
    return pd.read_csv(TRADES_FILE)


def get_equity_history():
    initialize_files()
    return pd.read_csv(EQUITY_FILE)


def reset_portfolio():
    """Reset the virtual account and clear its history."""

    state = {
        "cash": INITIAL_CASH,
        "eth_quantity": 0.0,
        "realized_pnl": 0.0,
        "average_cost": 0.0,
        "created_at": now_utc()
    }

    save_state(state)

    pd.DataFrame(columns=TRADE_COLUMNS).to_csv(
        TRADES_FILE, index=False
    )

    pd.DataFrame(columns=EQUITY_COLUMNS).to_csv(
        EQUITY_FILE, index=False
    )

    return get_portfolio()


if __name__ == "__main__":
    initialize_files()

    print("=" * 55)
    print("CRYPTOLAB V4.2 - PAPER TRADING ENGINE")
    print("=" * 55)

    portfolio = get_portfolio()

    for key, value in portfolio.items():
        print(f"{key}: {value}")

    print("\nVirtual trading engine initialized.")
