"""Read the hourly outside temperature for a place from the Open-Meteo archive (no key needed)."""

import json
import time

import pandas as pd
import requests

from src.contracts import CACHE_DIR

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_CACHE = CACHE_DIR / "open_meteo"


def read_temperature(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Return the temperature in degrees C for each hour between start and end (UTC)."""
    start_date, end_date = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    cache_file = _CACHE / f"{lat}_{lon}_{start_date}_{end_date}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
    else:
        params = {"latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date,
                  "hourly": "temperature_2m", "timezone": "UTC"}
        data = None
        for attempt in range(4):  # the connection sometimes drops: try again after a short wait
            try:
                response = requests.get(ARCHIVE_URL, params=params, timeout=60)
                response.raise_for_status()
                data = response.json()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        _CACHE.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
    hourly = data["hourly"]
    return pd.Series(hourly["temperature_2m"], index=pd.to_datetime(hourly["time"], utc=True), name="temp_c", dtype=float)
