"""Forecast a market's modal price N days ahead from its recent price history.

The model predicts the change from the last known price, using the price's recent trend,
the season and the crop/market. It is evaluated on the most recent weeks of data, which it
has not seen, against the naive guess "the price stays where it is".
"""
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from services import weather_history

MODEL_PATH = Path(__file__).resolve().parent / "price_model.joblib"
DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "historical_prices.csv"
WEATHER_PATH = DATA_PATH.with_name("historical_weather.csv")
WEATHER_FEATURES = ["rain_7", "temp_7", "humidity_7"]
# Today's price is estimated from reports this many days old at most when training.
NOW_MAX_GAP = 14
SIMILAR_DAYS = 8
# Past days this close to today are left out of the similar-weather comparison.
SIMILAR_SKIP_DAYS = 14
# Varieties of one crop sell at very different prices, so each has its own price series.
KEYS = ["crop", "state", "district", "market", "variety"]
SERIES = ["crop", "state", "market", "variety"]
CATEGORICAL = ["crop", "market_id"]
FEATURES = CATEGORICAL + ["gap_days", "month_sin", "month_cos", "log_price",
                          "vs_mean_7", "vs_mean_30", "vs_mean_90", "volatility_30", "days_since_previous"]
# A forecast is only offered for markets that reported within this many days.
MAX_STALE_DAYS = 45
HOLDOUT_DAYS = 90
MIN_SERIES_DAYS = 30
# With about a year of data the model overreacts, so only this share of its predicted change is applied.
DAMPING = 0.25


def load_history(csv_path=DATA_PATH):
    """One price per market, variety and day (the median across grades)."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[df["modal_price"] > 0].dropna(subset=KEYS + ["date", "modal_price"])
    # A market belongs to one district; renamed districts would otherwise split its history.
    latest_district = df.sort_values("date").groupby(SERIES)["district"].last()
    daily = df.groupby(SERIES + ["date"], as_index=False)["modal_price"].median()
    daily = daily[daily.groupby(SERIES)["date"].transform("size") >= MIN_SERIES_DAYS]
    daily = daily.join(latest_district, on=SERIES)
    return daily.sort_values(SERIES + ["date"]).reset_index(drop=True)


def _features(series):
    """Describe each day of one market's series using only that day and earlier."""
    s = series.set_index("date")["modal_price"]
    log = np.log(s)
    out = pd.DataFrame(index=s.index)
    out["log_price"] = log
    for days in (7, 30, 90):
        out[f"vs_mean_{days}"] = log - log.rolling(f"{days}D").mean()
    out["volatility_30"] = log.rolling("30D").std().fillna(0)
    out["days_since_previous"] = s.index.to_series().diff().dt.days.fillna(30)
    return out


def _examples(history, horizons=(1, 7, 14, 21, 30, 45, 60)):
    """Pair each known day with later days of the same market."""
    frames = []
    for market_id, (key, series) in enumerate(history.groupby(KEYS, sort=True)):
        base = _features(series)
        dates, logs = base.index.values, base["log_price"].values
        for horizon in horizons:
            target = np.searchsorted(dates, dates + np.timedelta64(horizon, "D"))
            ok = target < len(dates)
            gap = (dates[target[ok]] - dates[ok]) / np.timedelta64(1, "D")
            keep = gap <= horizon + 7
            rows = base[ok][keep].copy()
            rows["gap_days"] = gap[keep]
            target_dates = pd.DatetimeIndex(dates[target[ok]][keep])
            rows["target_date"] = target_dates
            angle = 2 * np.pi * target_dates.dayofyear / 365.25
            rows["month_sin"], rows["month_cos"] = np.sin(angle), np.cos(angle)
            rows["change"] = np.clip(logs[target[ok]][keep] - logs[ok][keep], -1.5, 1.5)
            rows["crop"], rows["market_id"] = key[0], market_id
            rows["origin_date"] = rows.index
            frames.append(rows.reset_index(drop=True))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["market_id", "origin_date", "target_date"])


def _fit(rows, crops, features=FEATURES):
    X = rows[features].copy()
    X["crop"] = X["crop"].map(crops)
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
        min_samples_leaf=80, l2_regularization=1.0, random_state=42,
        categorical_features=[name in CATEGORICAL for name in features])
    return model.fit(X, rows["change"])


def _predict_change(model, rows, crops, features=FEATURES):
    X = rows[features].copy()
    X["crop"] = X["crop"].map(crops)
    return DAMPING * model.predict(X)


def load_weather(path=WEATHER_PATH):
    """Per market: coordinates and seven-day weather summaries for each past date."""
    frame = pd.read_csv(path, parse_dates=["date"])
    return {key: {"latitude": float(days["latitude"].iloc[0]), "longitude": float(days["longitude"].iloc[0]),
                  "days": weather_history.summarise(days[["date", "temp", "rain", "humidity"]])}
            for key, days in frame.groupby(["state", "market"])}


def _train_now(history, weather, crops, cutoff):
    """Model for today's price: recent prices plus the weather of the week ending today."""
    examples = _examples(history, horizons=(1, 2, 3, 5, 7, 10, 14))
    examples = examples[examples["gap_days"] <= NOW_MAX_GAP].copy()
    keys = [key for key, _ in history.groupby(KEYS, sort=True)]
    values = [weather[(keys[m][1], keys[m][3])]["days"].reindex([d])[WEATHER_FEATURES].values[0]
              for m, d in zip(examples["market_id"], examples["target_date"])]
    examples[WEATHER_FEATURES] = np.array(values)
    features = FEATURES + WEATHER_FEATURES
    past = examples[examples["target_date"] <= cutoff]
    recent = examples[examples["origin_date"] > cutoff]
    actual = np.exp(recent["log_price"] + recent["change"])

    def errors(change):
        return (np.exp(recent["log_price"] + change) - actual).abs() / actual

    with_weather = errors(_predict_change(_fit(past, crops, features), recent, crops, features))
    without = errors(_predict_change(_fit(past, crops), recent, crops))
    accuracy = {crop: {"typical_error": float(with_weather[group].median()),
                       "error_80": float(with_weather[group].quantile(0.8)),
                       "naive_error": float(errors(0)[group].median())}
                for crop, group in recent.groupby("crop").groups.items()}
    scores = {"with_weather": with_weather, "prices_only": without, "last_price": errors(0)}
    return {"model": _fit(examples, crops, features), "accuracy": accuracy,
            "scores": {name: {"median_error_percent": round(float(e.median()) * 100, 2),
                              "mean_error_percent": round(float(e.mean()) * 100, 2)} for name, e in scores.items()}}


def train_model(csv_path=DATA_PATH, model_path=MODEL_PATH):
    history = load_history(csv_path)
    if len(history) < 500:
        raise ValueError("At least 500 daily market prices are required. Run python collect_data.py first.")
    examples = _examples(history)
    crops = {crop: code for code, crop in enumerate(sorted(history["crop"].unique()))}

    cutoff = history["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS)
    past = examples[examples["target_date"] <= cutoff]
    recent = examples[examples["origin_date"] > cutoff].copy()
    recent["change_hat"] = _predict_change(_fit(past, crops), recent, crops)
    actual = np.exp(recent["log_price"] + recent["change"])
    recent["error"] = (np.exp(recent["log_price"] + recent["change_hat"]) - actual).abs() / actual
    recent["naive_error"] = (np.exp(recent["log_price"]) - actual).abs() / actual

    # Typical (median) and 80th percentile error, per crop and forecast distance.
    recent["bucket"] = recent["gap_days"].map(_bucket)
    accuracy = {}
    for (crop, bucket), group in recent.groupby(["crop", "bucket"]):
        accuracy[(crop, bucket)] = {
            "typical_error": float(group["error"].median()), "error_80": float(group["error"].quantile(0.8)),
            "naive_error": float(group["naive_error"].median()), "samples": int(len(group))}
    overall = {int(b): {"model": round(float(g["error"].median()) * 100, 1),
                        "naive": round(float(g["naive_error"].median()) * 100, 1)}
               for b, g in recent.groupby("bucket")}

    weather = load_weather()
    now = _train_now(history, weather, crops, cutoff)

    markets = {}
    for market_id, (key, series) in enumerate(history.groupby(KEYS, sort=True)):
        last = _features(series).iloc[-1]
        station = weather[(key[1], key[3])]
        past_days = series.set_index("date")["modal_price"].to_frame().join(station["days"], how="inner").dropna()
        markets[key] = {"market_id": market_id, "latitude": station["latitude"], "longitude": station["longitude"],
                        "past_days": past_days, "last_date": series["date"].iloc[-1].date(),
                        "last_price": float(series["modal_price"].iloc[-1]), "records": int(len(series)),
                        "features": last.to_dict(),
                        "recent": [(d.date().isoformat(), float(p)) for d, p in
                                   zip(series["date"].iloc[-30:], series["modal_price"].iloc[-30:])]}

    joblib.dump({"model": _fit(examples, crops), "crops": crops, "markets": markets, "accuracy": accuracy, "now": now,
                 "rows": int(len(history)), "version": f"gb-{history['date'].max():%Y%m%d}"}, model_path)
    load_model.cache_clear()
    return {"daily_prices": int(len(history)), "markets": len(markets),
            "median_error_percent_by_days_ahead": overall, "todays_price_error": now["scores"], "model_path": str(model_path)}


def _bucket(gap_days):
    return 7 if gap_days <= 10 else 14 if gap_days <= 22 else 30


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model exists. Run python collect_data.py, then python train_model.py.")
    return joblib.load(MODEL_PATH)


def coverage(today=None):
    """Crop markets recent enough to forecast."""
    today = today or date.today()
    return [{**dict(zip(KEYS, key)), "last_date": m["last_date"].isoformat(), "last_price": m["last_price"]}
            for key, m in load_model()["markets"].items() if (today - m["last_date"]).days <= MAX_STALE_DAYS]


def predict_price(crop, state, district, market, variety, horizon_days, today=None):
    bundle = load_model()
    today = today or date.today()
    info = bundle["markets"].get((crop, state, district, market, variety))
    if not info or (today - info["last_date"]).days > MAX_STALE_DAYS:
        raise LookupError("There is no recent price history for this crop at this market. Choose one from the list.")
    target = today + timedelta(days=horizon_days)
    gap = (target - info["last_date"]).days
    angle = 2 * np.pi * target.timetuple().tm_yday / 365.25
    row = pd.DataFrame([{**info["features"], "crop": crop, "market_id": info["market_id"], "gap_days": gap,
                         "month_sin": np.sin(angle), "month_cos": np.cos(angle)}])
    value = info["last_price"] * float(np.exp(_predict_change(bundle["model"], row, bundle["crops"])[0]))
    accuracy = bundle["accuracy"].get((crop, _bucket(gap)))
    if accuracy is None:
        raise LookupError("Not enough recent data to measure how accurate a forecast for this crop would be.")
    spread = value * accuracy["error_80"]
    return {"predicted_price": round(value, 2), "unit": "INR/quintal",
            "indicative_error_range": [round(max(0, value - spread), 2), round(value + spread, 2)],
            "typical_error_percent": round(accuracy["typical_error"] * 100, 1),
            "beats_last_price": accuracy["typical_error"] < accuracy["naive_error"],
            "last_price": info["last_price"], "last_date": info["last_date"].isoformat(),
            "recent_prices": info["recent"], "target_date": target.isoformat(),
            "model_version": bundle["version"], "training_rows": bundle["rows"],
            "prediction_for_days_ahead": horizon_days}


def similar_weather(past_days, present, today):
    """Past market days whose week of weather was closest to the present one, with the price paid then."""
    past = past_days[past_days.index <= pd.Timestamp(today) - pd.Timedelta(days=SIMILAR_SKIP_DAYS)]
    if past.empty:
        return None
    # Rain is compared on a log scale: 0 mm vs 10 mm matters more than 90 mm vs 100 mm.
    scaled = past[WEATHER_FEATURES].assign(rain_7=np.log1p(past["rain_7"]))
    now = pd.Series({**present, "rain_7": np.log1p(present["rain_7"])})
    spread = scaled.std().replace(0, 1).fillna(1)
    distance = (((scaled - now) / spread) ** 2).sum(axis=1)
    closest = past.loc[distance.nsmallest(SIMILAR_DAYS).index].sort_index(ascending=False)
    return {"typical_price": float(closest["modal_price"].median()),
            "lowest_price": float(closest["modal_price"].min()), "highest_price": float(closest["modal_price"].max()),
            "days": [{"date": day.date().isoformat(), "price": float(row["modal_price"]),
                      "rain_7": round(float(row["rain_7"]), 1), "temp_7": round(float(row["temp_7"]), 1),
                      "humidity_7": round(float(row["humidity_7"]))} for day, row in closest.iterrows()]}


def estimate_today(crop, state, district, market, variety, today=None):
    """Today's likely price from recent prices and this week's weather at the market."""
    bundle = load_model()
    today = today or date.today()
    info = bundle["markets"].get((crop, state, district, market, variety))
    if not info or (today - info["last_date"]).days > MAX_STALE_DAYS:
        raise LookupError("There is no recent price history for this crop at this market. Choose one from the list.")
    accuracy = bundle["now"]["accuracy"].get(crop)
    if accuracy is None:
        raise LookupError("Not enough recent data to measure how accurate an estimate for this crop would be.")
    days = weather_history.recent(info["latitude"], info["longitude"], today)
    summary = weather_history.summarise(days)
    present = {name: float(summary.loc[pd.Timestamp(today), name]) for name in WEATHER_FEATURES}
    angle = 2 * np.pi * today.timetuple().tm_yday / 365.25
    gap = min(max((today - info["last_date"]).days, 1), NOW_MAX_GAP)
    row = pd.DataFrame([{**info["features"], **present, "crop": crop, "market_id": info["market_id"], "gap_days": gap,
                         "month_sin": np.sin(angle), "month_cos": np.cos(angle)}])
    change = _predict_change(bundle["now"]["model"], row, bundle["crops"], FEATURES + WEATHER_FEATURES)[0]
    value = info["last_price"] * float(np.exp(change))
    spread = value * accuracy["error_80"]
    return {"predicted_price": round(value, 2), "unit": "INR/quintal",
            "indicative_error_range": [round(max(0, value - spread), 2), round(value + spread, 2)],
            "typical_error_percent": round(accuracy["typical_error"] * 100, 1),
            "beats_last_price": accuracy["typical_error"] < accuracy["naive_error"],
            "last_price": info["last_price"], "last_date": info["last_date"].isoformat(),
            "recent_prices": info["recent"], "target_date": today.isoformat(),
            "weather": {name: round(value_, 1) for name, value_ in present.items()},
            "similar_weather": similar_weather(info["past_days"], present, today),
            "model_version": bundle["version"], "training_rows": bundle["rows"],
            "prediction_for_days_ahead": 0}
