import requests
import pandas as pd
from flask import current_app
from database import get_db
from ml.predictor import DATA_PATH

DATA_GOV_URL = "https://api.data.gov.in/resource/{resource_id}"

def latest_market_prices(crop, state=None, district=None, limit=30):
    key = current_app.config.get("DATA_GOV_API_KEY")
    resource = current_app.config.get("DATA_GOV_RESOURCE_ID")
    if not key or not resource:
        return collected_prices(crop, state, district, min(max(limit, 1), 100))
    params = {"api-key": key, "format": "json", "limit": min(max(limit, 1), 100), "filters[commodity]": crop}
    if state: params["filters[state]"] = state
    if district: params["filters[district]"] = district
    response = requests.get(DATA_GOV_URL.format(resource_id=resource), params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("records", [])
    return [{
        "crop": row.get("commodity"), "state": row.get("state"),
        "district": row.get("district"), "market": row.get("market"),
        "date": row.get("arrival_date"), "min_price": _num(row.get("min_price")),
        "max_price": _num(row.get("max_price")), "modal_price": _num(row.get("modal_price")),
        "unit": "INR/quintal", "source": "data.gov.in"
    } for row in rows]

def collected_prices(crop, state, district, limit):
    """Latest prices from the copy of data.gov.in data that collect_data.py saved."""
    if not DATA_PATH.exists():
        raise RuntimeError("Government market data has not been collected yet.")
    df = pd.read_csv(DATA_PATH)
    df = df[df["crop"] == crop]
    if state: df = df[df["state"] == state]
    if district: df = df[df["district"] == district]
    # Every variety and grade reported on each market's latest day.
    df = df[df["date"] == df.groupby(["state", "market"])["date"].transform("max")]
    df = df.sort_values(["date", "market", "variety"], ascending=[False, True, True]).head(limit)
    return [{**row, "unit": "INR/quintal", "source": "data.gov.in"} for row in df.to_dict("records")]

def _num(v):
    try: return float(str(v).replace(",", ""))
    except (TypeError, ValueError): return None

def import_csv_rows(rows):
    db = get_db()
    db.executemany("""INSERT INTO historical_market_prices
      (crop,state,district,market,price_date,min_price,max_price,modal_price,source)
      VALUES (:crop,:state,:district,:market,:date,:min_price,:max_price,:modal_price,:source)""", rows)
    db.commit()
