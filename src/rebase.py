"""Read time series from the Rebase Grid API (https://grid.rebase.energy/docs/v1).

Every response is saved in data/cache/rebase/, so the same data is never fetched twice.
The API works without a key at 20 time series per minute. A free key allows 240 requests per
minute: put it in the environment variable REBASE_API_KEY (never in a file in Git).
"""

import hashlib
import json
import os
import time

import pandas as pd
import requests

from src.contracts import CACHE_DIR

API = "https://grid.rebase.energy/api/v1"
PROVIDER = "entsoe"
_CACHE = CACHE_DIR / "rebase"
_last_call = 0.0


def _wait_for_rate_limit() -> None:
    """Sleep so that we stay below the request limit."""
    global _last_call
    gap = 0.3 if os.environ.get("REBASE_API_KEY") else 3.3  # seconds between requests
    time.sleep(max(0.0, _last_call + gap - time.monotonic()))
    _last_call = time.monotonic()


def get_json(path: str, params: dict | None = None) -> dict:
    """GET one API path. Use the saved response if we have it."""
    params = params or {}
    key = hashlib.sha1(json.dumps([path, sorted(params.items())]).encode()).hexdigest()
    cache_file = _CACHE / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    headers = {"X-API-Key": os.environ["REBASE_API_KEY"]} if os.environ.get("REBASE_API_KEY") else {}
    for _ in range(5):
        _wait_for_rate_limit()
        response = requests.get(API + path, params=params, headers=headers, timeout=60)
        if response.status_code in (429, 503):  # too fast or busy: wait as long as the API says
            time.sleep(float(response.headers.get("Retry-After", 20)) + 1)
            continue
        response.raise_for_status()
        data = response.json()
        _CACHE.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
        return data
    raise RuntimeError(f"The Rebase API did not answer for {path}")


def list_series(zone: str) -> pd.DataFrame:
    """Return the time series that exist for a zone: name, provider, data_type."""
    return pd.DataFrame(get_json(f"/entities/{zone}/timeseries")["timeseries"])


def read_values(zone: str, name: str, start: pd.Timestamp, end: pd.Timestamp,
                provider: str = PROVIDER) -> pd.Series:
    """Return the values of one time series between start and end (UTC), indexed by time."""
    data = get_json(
        f"/entities/{zone}/timeseries/{name}/values",
        {"provider": provider, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
    )
    points = data.get("points", [])
    if not points:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=name)
    frame = pd.DataFrame(points)
    return pd.Series(frame["value"].to_numpy(float), index=pd.to_datetime(frame["valid_time"], utc=True), name=name)
