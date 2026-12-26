"""Daily weather at each mandi from Open-Meteo: past days for training, recent days for today's estimate."""
from datetime import date
from functools import lru_cache

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY = {"temperature_2m_mean": "temp", "precipitation_sum": "rain", "relative_humidity_2m_mean": "humidity"}


def _daily(url, latitude, longitude, **period):
    response = requests.get(url, params={"latitude": latitude, "longitude": longitude, "timezone": "Asia/Kolkata",
                                         "daily": ",".join(DAILY), **period}, timeout=30)
    response.raise_for_status()
    frame = pd.DataFrame(response.json()["daily"]).rename(columns={"time": "date", **DAILY})
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.dropna()


def archive(latitude, longitude, start, end):
    return _daily(ARCHIVE_URL, latitude, longitude, start_date=start.isoformat(), end_date=end.isoformat())


@lru_cache(maxsize=64)
def recent(latitude, longitude, today: date):
    """The last ten days including today. `today` is part of the cache key, so it refreshes daily."""
    return _daily(FORECAST_URL, latitude, longitude, past_days=10, forecast_days=1)


def summarise(days):
    """Weather over the seven days ending on each date: rain total, mean temperature and humidity."""
    days = days.set_index("date").sort_index()
    rolling = days.rolling("7D")
    return pd.DataFrame({"rain_7": rolling["rain"].sum(), "temp_7": rolling["temp"].mean(),
                         "humidity_7": rolling["humidity"].mean()})
