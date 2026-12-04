"""The baseline forecast: "the value at this hour is the same as on the last day that we know".

A machine learning forecast must beat this simple rule. If it does not, we use this rule.
"""

import numpy as np
import pandas as pd

VALUE_COLUMNS = ["price_eur_mwh", "ci_g_kwh"]


def persistence_forecast(grid: pd.DataFrame, made_at: pd.Timestamp, horizons=range(1, 25),
                         latency_h: int = 2) -> pd.DataFrame:
    """Forecast the hours after `made_at` from the newest known value at the same hour of day.

    `latency_h`: the newest data is this many hours old when we make the forecast.
    The function only reads rows that are older than `made_at - latency_h`, so it cannot
    see the future.
    """
    horizons = np.asarray(list(horizons))
    # Go back whole days until the value is old enough to be known.
    lag_h = 24 * np.ceil((horizons + latency_h) / 24).astype(int)
    target_ts = made_at + pd.to_timedelta(horizons, unit="h")
    source_ts = target_ts - pd.to_timedelta(lag_h, unit="h")

    frames = []
    for zone, zone_grid in grid.groupby("zone", sort=False):
        known = zone_grid.set_index("ts")[VALUE_COLUMNS].reindex(source_ts)
        known.index = target_ts
        known = known.rename_axis("ts").reset_index()
        known["zone"] = zone
        known["horizon_h"] = horizons
        frames.append(known)
    out = pd.concat(frames, ignore_index=True)
    out["is_mock"] = bool(grid["is_mock"].any()) if "is_mock" in grid else False
    return out[["ts", "zone", *VALUE_COLUMNS, "horizon_h", "is_mock"]]


def mae(actual, predicted) -> float:
    """Mean absolute error: the average size of the error. Lower is better. Empty values are skipped."""
    error = np.abs(np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))
    return float(np.nanmean(error))
