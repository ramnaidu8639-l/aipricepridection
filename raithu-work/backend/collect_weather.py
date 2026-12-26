"""Download daily weather for every mandi in historical_prices.csv into datasets/historical_weather.csv.

Uses Open-Meteo's historical weather archive (no API key). Run after collect_data.py:

    python collect_weather.py
"""
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests

from ml.predictor import DATA_PATH, WEATHER_PATH
from services.weather_history import archive

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
# Mandi towns the geocoder knows under another spelling.
SPELLINGS = {"Kalwakurthy": "Kalwakurti"}


def locate(market, district, state):
    """Coordinates of the market town, falling back to the district."""
    town = re.sub(r"\(.*?\)|APMC|,.*", "", market).strip()
    for name in (SPELLINGS.get(town, town), district):
        response = requests.get(GEOCODE_URL, params={"name": name, "count": 10, "countryCode": "IN"}, timeout=30)
        response.raise_for_status()
        for place in response.json().get("results") or []:
            # Open-Meteo still files some Telangana towns under Andhra Pradesh.
            if place.get("admin1") in (state, "Telangana", "Andhra Pradesh"):
                return name, place["latitude"], place["longitude"]
    raise ValueError(f"Could not locate {market}, {district}")


def main():
    prices = pd.read_csv(DATA_PATH, parse_dates=["date"])
    start = prices["date"].min().date() - timedelta(days=30)
    end = date.today() - timedelta(days=1)
    markets = prices.sort_values("date").groupby(["state", "market"])["district"].last()
    frames = []
    for (state, market), district in markets.items():
        place, latitude, longitude = locate(market, district, state)
        days = archive(latitude, longitude, start, end)
        days = days.assign(state=state, market=market, latitude=round(latitude, 4), longitude=round(longitude, 4))
        frames.append(days)
        print(f"{market}: {len(days)} days at {place} ({latitude:.2f}, {longitude:.2f})", flush=True)
        time.sleep(1)
    columns = ["state", "market", "latitude", "longitude", "date", "temp", "rain", "humidity"]
    pd.concat(frames)[columns].to_csv(WEATHER_PATH, index=False, date_format="%Y-%m-%d")


if __name__ == "__main__":
    main()
