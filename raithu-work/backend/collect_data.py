"""Collect mandi price history from data.gov.in (Government of India) into datasets/historical_prices.csv.

Uses the "Variety-wise Daily Market Prices" resource. Set DATA_GOV_API_KEY to your own key;
without it the portal's public sample key is used, which returns 10 rows per request and is
rate limited, so a full run takes a long time.

    python collect_data.py

Raw responses are cached in datasets/cache/, so an interrupted run resumes where it stopped.
"""
import csv
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

URL = "https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24"
SAMPLE_KEY = "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b"
KEY = os.getenv("DATA_GOV_API_KEY") or SAMPLE_KEY
PAGE = 10 if KEY == SAMPLE_KEY else 1000
WORKERS = 1
# The portal stalls requests sent with the default Python client name.
HEADERS = {"User-Agent": "raithu-mitra/1.0"}
# The portal blocks keys that send requests quickly.
PAUSE_SECONDS = 4 if KEY == SAMPLE_KEY else 0.5
CACHE = BASE_DIR / "datasets" / "cache"
OUTPUT = BASE_DIR / "datasets" / "historical_prices.csv"
STATES = ["Andhra Pradesh", "Telangana"]
MARKETS_PER_CROP = 3
MAX_ROWS_PER_MARKET = 1500
# App crop name -> data.gov.in commodity names.
CROPS = {
    "Paddy": ["Paddy(Common)", "Paddy(Dhan)(Common)"],
    "Maize": ["Maize"],
    "Cotton": ["Cotton"],
    "Chilli": ["Dry Chillies", "Chili Red"],
    "Groundnut": ["Groundnut"],
    "Turmeric": ["Turmeric"],
    "Tomato": ["Tomato"],
    "Onion": ["Onion"],
    "Sugarcane": ["Sugarcane"],
    "Red gram": ["Red gram/Arhar/Tur(whole)", "Arhar (Tur/Red Gram)(Whole)", "Arhar(Tur/Red Gram)(Whole)"],
}
COMMODITY_TO_CROP = {name: crop for crop, names in CROPS.items() for name in names}
FIELDS = ["crop", "state", "district", "market", "date", "min_price", "max_price", "modal_price", "variety", "grade"]


def fetch(filters, offset):
    params = {"format": "json", "limit": PAGE, "offset": offset,
              **{f"filters[{k}]": v for k, v in filters.items()}}
    cached = CACHE / (hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest() + ".json")
    if cached.exists():
        return json.loads(cached.read_text())
    for attempt in range(20):
        try:
            response = requests.get(URL, params={**params, "api-key": KEY}, headers=HEADERS, timeout=60)
            if response.status_code == 200:
                payload = response.json()
                result = {"total": int(payload.get("total", 0)), "records": payload.get("records", [])}
                cached.write_text(json.dumps(result))
                time.sleep(PAUSE_SECONDS)
                return result
            reason = f"HTTP {response.status_code}"
        except (requests.RequestException, ValueError) as error:
            # Never print the exception itself: its URL contains the API key.
            reason = type(error).__name__
        print(f"  retry {attempt + 1}: {reason}", flush=True)
        time.sleep(90 if reason == "HTTP 429" else min(15 * (attempt + 1), 120))
    print(f"  gave up on {filters} offset {offset}", flush=True)
    return None


def fetch_all(pool, filters, max_rows=None):
    first = fetch(filters, 0)
    if not first:
        return []
    total = min(first["total"], max_rows or first["total"])
    rest = pool.map(lambda offset: fetch(filters, offset), range(PAGE, total, PAGE))
    return first["records"] + [row for page in rest if page for row in page["records"]]


def find_markets(pool):
    """Pick the markets that report each crop most often on recent market days."""
    seen = Counter()
    # Harvest seasons differ by crop, so look at days spread through the past year.
    for days_ago in (10, 190):
        day = date.today() - timedelta(days=days_ago)
        if day.weekday() == 6:
            day -= timedelta(days=1)
        for state in STATES:
            rows = fetch_all(pool, {"State": state, "Arrival_Date": day.strftime("%d/%m/%Y")})
            print(f"{state} {day}: {len(rows)} rows", flush=True)
            for row in rows:
                crop = COMMODITY_TO_CROP.get(row["Commodity"])
                if crop:
                    seen[(crop, row["State"], row["Market"], row["Commodity"])] += 1
    ranked = {crop: [key for key, _ in seen.most_common() if key[0] == crop] for crop in CROPS}
    # Every crop's busiest market first, so a partial run already covers all crops.
    return [ranked[crop][i] for i in range(MARKETS_PER_CROP) for crop in CROPS if i < len(ranked[crop])]


def save(rows):
    ordered = sorted(rows.values(), key=lambda r: (r["crop"], r["state"], r["market"], r["date"], r["variety"], r["grade"]))
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    return len(ordered)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"Using {'the public sample key' if KEY == SAMPLE_KEY else 'your API key'}", flush=True)
    rows = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        markets = find_markets(pool)
        print(f"Collecting {len(markets)} crop markets", flush=True)
        for number, (crop, state, market, commodity) in enumerate(markets, 1):
            filters = {"State": state, "Commodity": commodity, "Market": market}
            records = fetch_all(pool, filters, MAX_ROWS_PER_MARKET)
            for r in records:
                day, month, year = r["Arrival_Date"].split("/")
                row = {"crop": crop, "state": r["State"], "district": r["District"], "market": r["Market"],
                       "date": f"{year}-{month}-{day}", "min_price": r["Min_Price"], "max_price": r["Max_Price"],
                       "modal_price": r["Modal_Price"], "variety": r["Variety"], "grade": r["Grade"]}
                rows[(crop, row["state"], row["market"], row["date"], row["variety"], row["grade"])] = row
            total = save(rows)
            print(f"[{number}/{len(markets)}] {crop} {market}: {len(records)} rows (total {total})", flush=True)


if __name__ == "__main__":
    main()
