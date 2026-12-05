"""The carbon price: EUR for one tonne of CO2 (the EU ETS allowance, code EU_CARBON_EUR).

Run:  python -m src.carbon_price

Source: OilPriceAPI. Its demo endpoint needs no key and allows 25 requests per day, so we ask
at most one time per day and save the answer in data/cache/carbon_price/.
If the API does not answer, we use the value of docs/DESIGN.md (82.16 EUR/t on 19 Nov 2026)
and say so: `is_fallback` is True.
"""

import json

import pandas as pd
import requests

from src.contracts import CACHE_DIR, CARBON_PRICE_FALLBACK_DATE, CARBON_PRICE_FALLBACK_EUR_T

URL = "https://api.oilpriceapi.com/v1/demo/prices"
CODE = "EU_CARBON_EUR"
_CACHE = CACHE_DIR / "carbon_price"
FALLBACK = {"eur_t": CARBON_PRICE_FALLBACK_EUR_T, "date": CARBON_PRICE_FALLBACK_DATE, "is_fallback": True}


def parse_price(data: dict) -> dict:
    """Read the price and its date from one API answer. Stop if the answer is not the carbon price in EUR."""
    row = next(r for r in data["data"]["prices"] if r["code"] == CODE)
    if row["currency"] != "EUR" or not row["price"] > 0:
        raise ValueError(f"Unexpected carbon price row: {row}")
    return {"eur_t": float(row["price"]), "date": row["updated_at"][:10], "is_fallback": False}


def carbon_price(today: pd.Timestamp | None = None) -> dict:
    """Return {"eur_t", "date", "is_fallback"}. Fetch at most one time per day; else read the saved answer."""
    today = today or pd.Timestamp.now(tz="UTC")
    cache_file = _CACHE / f"{today:%Y-%m-%d}.json"
    if cache_file.exists():
        return parse_price(json.loads(cache_file.read_text()))
    try:
        response = requests.get(URL, params={"by_code": CODE}, timeout=30)
        response.raise_for_status()
        data = response.json()
        price = parse_price(data)
    except (requests.RequestException, ValueError, KeyError, StopIteration) as error:
        print(f"WARNING: no carbon price from the API ({error}). Using the fallback of {FALLBACK['date']}.")
        return dict(FALLBACK)
    _CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return price


if __name__ == "__main__":
    print(carbon_price())
