
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

PRICE_FILE = DATA_DIR / "eth_prices.csv"
LIVE_FILE = DATA_DIR / "ai_prediction.csv"
HISTORY_FILE = DATA_DIR / "ai_prediction_history_v5.csv"
METRICS_FILE = DATA_DIR / "ai_prediction_daily_metrics_v5.csv"

HISTORY_COLUMNS = [
    "prediction_timestamp",
    "prediction_date",
    "target_date",
    "reference_price_usd",
    "predicted_direction",
    "up_probability_pct",
    "down_probability_pct",
    "model",
    "actual_price_usd",
    "actual_direction",
    "status",
    "correct",
]


def daily_closes():
    df = pd.read_csv(PRICE_FILE)

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
    )
    df["price_usd"] = pd.to_numeric(
        df["price_usd"], errors="coerce"
    )

    df = df.dropna(subset=["date", "price_usd"])
    df = df.sort_values("date")

    df["day"] = df["date"].dt.floor("D")

    return df.groupby("day")["price_usd"].last()


def repair_dates(history):
    timestamps = pd.to_datetime(
        history["prediction_timestamp"],
        utc=True,
        errors="coerce",
    )

    missing_prediction = history["prediction_date"].isna() | (
        history["prediction_date"].astype(str).str.strip() == ""
    )

    missing_target = history["target_date"].isna() | (
        history["target_date"].astype(str).str.strip() == ""
    )

    history.loc[missing_prediction, "prediction_date"] = (
        timestamps[missing_prediction]
        .dt.floor("D")
        .astype("string")
    )

    history.loc[missing_target, "target_date"] = (
        timestamps[missing_target]
        .dt.floor("D")
        .add(pd.Timedelta(days=1))
        .astype("string")
    )

    return history


def main():

    if not PRICE_FILE.exists():
        raise FileNotFoundError(PRICE_FILE)

    if not LIVE_FILE.exists():
        raise FileNotFoundError(LIVE_FILE)

    live = pd.read_csv(LIVE_FILE)

    if HISTORY_FILE.exists():
        history = pd.read_csv(HISTORY_FILE)
    else:
        history = pd.DataFrame(columns=HISTORY_COLUMNS)

    for col in HISTORY_COLUMNS:
        if col not in history.columns:
            history[col] = pd.NA

    for col in [
        "prediction_timestamp",
        "prediction_date",
        "target_date",
        "reference_price_usd",
        "predicted_direction",
        "up_probability_pct",
        "down_probability_pct",
        "model",
    ]:
        if col not in live.columns:
            raise ValueError(f"Missing live prediction column: {col}")

    live = live.copy()

    for col in HISTORY_COLUMNS:
        if col not in live.columns:
            live[col] = pd.NA

    live = live[HISTORY_COLUMNS[:8]]

    known = set(
        history["prediction_timestamp"].dropna().astype(str)
    )

    new_rows = live[
        ~live["prediction_timestamp"].astype(str).isin(known)
    ].copy()

    if not new_rows.empty:
        new_rows["actual_price_usd"] = pd.NA
        new_rows["actual_direction"] = pd.NA
        new_rows["status"] = "PENDING"
        new_rows["correct"] = pd.NA

        history = pd.concat(
            [history, new_rows],
            ignore_index=True,
        )

    history = repair_dates(history)

    history["reference_price_usd"] = pd.to_numeric(
        history["reference_price_usd"],
        errors="coerce",
    )

    history["target_date"] = pd.to_datetime(
        history["target_date"],
        utc=True,
        errors="coerce",
    )

    prices = daily_closes()

    # Only resolve a forecast after its entire target UTC day
    # has finished and the corresponding price data exists.
    now = pd.Timestamp.now(tz="UTC")
    current_utc_day = now.floor("D")

    for idx, row in history.iterrows():

        target = row["target_date"]

        if pd.isna(target):
            continue

        target = target.floor("D")

        if target >= current_utc_day:
            history.at[idx, "status"] = "PENDING"
            continue

        if target not in prices.index:
            history.at[idx, "status"] = "PENDING"
            continue

        reference = row["reference_price_usd"]

        if pd.isna(reference):
            continue

        actual = float(prices.loc[target])

        predicted = str(
            row["predicted_direction"]
        ).upper()

        actual_direction = (
            "UP" if actual > reference else "DOWN"
        )

        history.at[idx, "actual_price_usd"] = actual
        history.at[idx, "actual_direction"] = actual_direction
        history.at[idx, "status"] = "RESOLVED"
        history.at[idx, "correct"] = (
            predicted == actual_direction
        )

    history = history.sort_values(
        "prediction_timestamp"
    ).reset_index(drop=True)

    history.to_csv(HISTORY_FILE, index=False)

    resolved = history[
        history["status"] == "RESOLVED"
    ].copy()

    if not resolved.empty:

        resolved["correct"] = (
            resolved["correct"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        resolved["target_date"] = (
            resolved["target_date"]
            .dt.strftime("%Y-%m-%d")
        )

        metrics = resolved.groupby(
            "target_date"
        ).agg(
            predictions=("correct", "size"),
            correct_predictions=("correct", "sum"),
            accuracy_pct=(
                "correct",
                lambda s: s.mean() * 100,
            ),
        ).reset_index()

    else:
        metrics = pd.DataFrame(columns=[
            "target_date",
            "predictions",
            "correct_predictions",
            "accuracy_pct",
        ])

    metrics.to_csv(METRICS_FILE, index=False)

    print("\nCRYPTOLAB V5.0 TRACKER")
    print("=" * 40)
    print("Total forecasts:", len(history))
    print("Resolved:", len(resolved))
    print("Pending:", int(
        (history["status"] == "PENDING").sum()
    ))
    print("Repaired dates:", history["target_date"].notna().sum())
    print("History:", HISTORY_FILE)
    print("Metrics:", METRICS_FILE)


if __name__ == "__main__":
    main()
