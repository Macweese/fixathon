"""Read the hourly outside temperature for a place from the Open-Meteo archive (no key needed)."""

import json
import time

import pandas as pd
import requests

from src.contracts import CACHE_DIR

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_CACHE = CACHE_DIR / "open_meteo"


def _to_series(data: dict) -> pd.Series:
    hourly = data["hourly"]
    return pd.Series(hourly["temperature_2m"], index=pd.to_datetime(hourly["time"], utc=True), name="temp_c", dtype=float)


def _saved_temperature(lat: float, lon: float) -> pd.Series:
    """Return all temperatures for this place that are in the cache, from earlier requests."""
    parts = [_to_series(json.loads(f.read_text())) for f in sorted(_CACHE.glob(f"{lat}_{lon}_*.json"))]
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="temp_c")
    saved = pd.concat(parts)
    return saved[~saved.index.duplicated()].sort_index()


def read_temperature(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Return the temperature in degrees C for each hour between start and end (UTC).

    Open-Meteo has a request limit for each day. If it refuses the request, we use the
    temperatures from earlier requests and print a warning. Hours that we do not have stay empty.
    """
    start_date, end_date = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    cache_file = _CACHE / f"{lat}_{lon}_{start_date}_{end_date}.json"
    if cache_file.exists():
        return _to_series(json.loads(cache_file.read_text()))

    params = {"latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date,
              "hourly": "temperature_2m", "timezone": "UTC"}
    for attempt in range(4):  # the connection sometimes drops: try again after a short wait
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            break
        except requests.RequestException as error:
            refused = getattr(error.response, "status_code", None) == 429  # request limit: do not try again
            if refused or attempt == 3:
                saved = _saved_temperature(lat, lon)
                if saved.empty:
                    raise
                print(f"  WARNING: Open-Meteo did not answer ({error}). Using {len(saved)} saved hours; the rest is empty.")
                return saved
            time.sleep(2 * (attempt + 1))
    _CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return _to_series(data)
