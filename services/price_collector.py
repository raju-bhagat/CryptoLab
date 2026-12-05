
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

# CryptoLab configuration
COIN_ID = "ethereum"
CURRENCY = "usd"
DAYS = 365

# API endpoint
API_URL = (
    f"https://api.coingecko.com/api/v3/"
    f"coins/{COIN_ID}/market_chart"
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = DATA_DIR / "eth_prices.csv"


def collect_eth_data():

    print("Starting CryptoLab Price Collector...")

    params = {
        "vs_currency": CURRENCY,
        "days": DAYS
    }

    headers = {
        "accept": "application/json"
    }

    try:
        response = requests.get(
            API_URL,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        prices = pd.DataFrame(
            data["prices"],
            columns=["timestamp", "price_usd"]
        )

        volumes = pd.DataFrame(
            data["total_volumes"],
            columns=["timestamp", "volume_usd"]
        )

        market_caps = pd.DataFrame(
            data["market_caps"],
            columns=["timestamp", "market_cap_usd"]
        )

        # Combine all market information
        df = prices.merge(
            volumes,
            on="timestamp",
            how="outer"
        )

        df = df.merge(
            market_caps,
            on="timestamp",
            how="outer"
        )

        # Convert timestamps into readable UTC dates
        df["date"] = pd.to_datetime(
            df["timestamp"],
            unit="ms",
            utc=True
        )

        df = df.drop(columns=["timestamp"])

        df = df[
            [
                "date",
                "price_usd",
                "volume_usd",
                "market_cap_usd"
            ]
        ]

        # Remove duplicate records
        df = df.drop_duplicates(subset=["date"])

        # Merge with existing historical data
        if CSV_FILE.exists():
            old_data = pd.read_csv(
                CSV_FILE,
                parse_dates=["date"]
            )

            df = pd.concat(
                [old_data, df],
                ignore_index=True
            )

        df["date"] = pd.to_datetime(
            df["date"],
            utc=True
        )

        df = df.drop_duplicates(
            subset=["date"],
            keep="last"
        )

        df = df.sort_values("date")

        # Save dataset
        df.to_csv(
            CSV_FILE,
            index=False
        )

        print("\nData collection successful!")
        print(f"Records saved: {len(df)}")
        print(f"File location: {CSV_FILE}")

        print("\nLatest ETH records:")
        print(df.tail(5).to_string(index=False))

        return df

    except requests.exceptions.HTTPError as error:
        print("API returned an HTTP error:", error)

    except requests.exceptions.RequestException as error:
        print("Network error:", error)

    except (KeyError, ValueError) as error:
        print("Invalid API response:", error)

    return None


if __name__ == "__main__":
    collect_eth_data()
