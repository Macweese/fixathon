"""Forecast the carbon intensity of the next day for each zone. Write data/forecast.parquet.

Run:  python -m src.forecast --days 30

How the plan for "tomorrow" is made:
- Each day at 16:00 UTC we plan the next market day (midnight to midnight, Central European time).
- At that time the day-ahead PRICES of the next day are in the Rebase Grid API. So we do not
  forecast the price. We read it. (At 13:00 UTC the prices were there on only half of the days:
  see docs/research/L3.md.)
- The CARBON INTENSITY of the next day is not known. This file forecasts it.
- The newest carbon data is LATENCY_H hours old when we make the forecast.

The model is LightGBM (gradient boosted trees), one model for each zone.
The test is a "walk forward" test: for each test day, the model learns only from hours that
were known at the decision time of that day. It never sees the future.
"""

import argparse

import numpy as np
import pandas as pd

from src.baseline import mae
from src.contracts import FORECAST_COLUMNS, FORECAST_PATH, load_grid

DECISION_HOUR_UTC = 16        # measured: the API has the prices of the next day at this time (docs/research/L3.md)
MARKET_TZ = "Europe/Berlin"   # all five zones use this market day
LATENCY_H = 3                 # measured: the hour that starts 3 hours before is the newest hour with complete
                              # generation data on most days (docs/research/L3.md, finding 3)
MIN_TRAIN_HOURS = 24 * 14     # do not forecast with less history than this

FEATURES = [
    "ci_same_hour",    # carbon intensity at the same hour on the newest known day (this is the baseline)
    "ci_last_day",     # mean carbon intensity of the newest 24 known hours
    "ci_last",         # newest known carbon intensity
    "ci_last_week",    # carbon intensity at the same hour one week before
    "price",           # day-ahead price of the target hour (known)
    "price_day",       # mean day-ahead price of the target day (known)
    "price_change",    # price of the target hour minus price at the same hour on the newest known day
    "price_last_day",  # mean price of the newest 24 known hours
    "hour",            # local hour of the day
    "weekday",         # 0 = Monday
]

MODEL_SETTINGS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 8, "min_child_samples": 20,
                  "random_state": 0, "n_jobs": 1, "verbose": -1}


def decision_time(ts: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the time at which the plan for each hour `ts` is made: DECISION_HOUR_UTC on the day before."""
    local_day = ts.tz_convert(MARKET_TZ).tz_localize(None).normalize()
    return (local_day - pd.Timedelta(days=1)).tz_localize("UTC") + pd.Timedelta(hours=DECISION_HOUR_UTC)


def hours_of_planned_day(made_at: pd.DatetimeIndex) -> np.ndarray:
    """Return how many hours the market day has that is planned at each decision time.

    This is 24, but 23 or 25 on the two days of the year when the clocks change.
    """
    day = (made_at - pd.Timedelta(hours=DECISION_HOUR_UTC)).tz_localize(None) + pd.Timedelta(days=1)  # local midnight
    start, end = day.tz_localize(MARKET_TZ), (day + pd.Timedelta(days=1)).tz_localize(MARKET_TZ)
    return ((end - start) / pd.Timedelta(hours=1)).astype(int).to_numpy()


def zone_features(zone_grid: pd.DataFrame) -> pd.DataFrame:
    """Return one row for each hour of one zone, with the target and the features.

    Every feature uses only values that are known at the decision time of that hour:
    carbon values that are at least LATENCY_H hours older than the decision time, and day-ahead prices.
    """
    hourly = zone_grid.set_index("ts").sort_index()
    hourly = hourly.reindex(pd.date_range(hourly.index[0], hourly.index[-1], freq="h"))
    ts = hourly.index
    made_at = decision_time(ts)
    newest = made_at - pd.Timedelta(hours=LATENCY_H)              # newest known hour
    horizon = ((ts - made_at) / pd.Timedelta(hours=1)).astype(int)
    lag = pd.to_timedelta(24 * np.ceil((horizon + LATENCY_H) / 24), unit="h")  # whole days back, until known

    ci, price, temp = hourly["ci_g_kwh"], hourly["price_eur_mwh"], hourly["temp_c"]
    local = ts.tz_convert(MARKET_TZ)
    local_day = local.tz_localize(None).normalize()

    out = pd.DataFrame(index=ts)
    out["made_at"] = made_at
    out["horizon_h"] = horizon
    out["ci_actual"] = ci
    out["ci_same_hour"] = ci.reindex(ts - lag).to_numpy()
    out["ci_last_day"] = ci.rolling(24, min_periods=12).mean().reindex(newest).to_numpy()
    out["ci_last"] = ci.reindex(newest).to_numpy()
    out["ci_last_week"] = ci.reindex(ts - pd.Timedelta(days=7)).to_numpy()
    out["price"] = price
    out["price_day"] = price.groupby(local_day).transform("mean")
    out["price_change"] = price - price.reindex(ts - lag).to_numpy()
    out["price_last_day"] = price.rolling(24, min_periods=12).mean().reindex(newest).to_numpy()
    out["hour"] = local.hour
    out["weekday"] = local.dayofweek
    out["temp_c"] = temp.reindex(ts - lag).to_numpy()           # simple rule: same as the newest known day
    return out.rename_axis("ts")


def fit(train: pd.DataFrame):
    """Train one LightGBM model on the rows of `train` that have a target value. Return the model."""
    # LightGBM is imported here, and not at the top of the file. The app imports this file to read a saved
    # forecast. It must start on a computer where LightGBM does not load (on a Mac, LightGBM needs "libomp").
    import lightgbm as lgb

    train = train.dropna(subset=["ci_actual"])
    return lgb.LGBMRegressor(**MODEL_SETTINGS).fit(train[FEATURES], train["ci_actual"])


def planned_days(features: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the decision times of the complete market days in `features`, oldest first.

    The first and the last day of the table can be cut short. We forecast only complete market days.
    """
    hours_in_day = features.groupby("made_at").size()
    return hours_in_day.index[hours_in_day.to_numpy() == hours_of_planned_day(hours_in_day.index)]


def walk_forward(features: pd.DataFrame, days: int) -> pd.DataFrame:
    """Forecast each of the newest `days` market days of one zone, one day at a time.

    For each day, the model is trained on the hours that were known at the decision time.
    """
    parts = []
    for made_at in planned_days(features)[-days:]:
        train = features[features.index <= made_at - pd.Timedelta(hours=LATENCY_H)]
        test = features[features["made_at"] == made_at]
        if train["ci_actual"].notna().sum() < MIN_TRAIN_HOURS:
            continue
        test = test.assign(ci_g_kwh=fit(train).predict(test[FEATURES]))
        # No price for an hour: the price data has a gap. We do not make a forecast for that hour.
        parts.append(test[test["price"].notna()])
    return pd.concat(parts) if parts else features.iloc[:0].assign(ci_g_kwh=[])


def backtest(grid: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Return the day-ahead forecast of the newest `days` days for all zones.

    The result has the forecast columns of the shared format, and these extra columns:
    `ci_baseline` (the simple rule), `ci_actual` (what happened), `temp_c` and `made_at`.
    """
    parts = []
    for zone, zone_grid in grid.groupby("zone", sort=False):
        result = walk_forward(zone_features(zone_grid), days).reset_index()
        result["zone"] = zone
        parts.append(result)
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"price": "price_eur_mwh", "ci_same_hour": "ci_baseline"})
    out["is_mock"] = bool(grid["is_mock"].any())
    return out[[*FORECAST_COLUMNS, "ci_baseline", "ci_actual", "temp_c", "made_at"]]


def scores(result: pd.DataFrame) -> pd.DataFrame:
    """Return the mean absolute error of the model and of the baseline for each zone (g CO2e/kWh)."""
    rows = []
    for zone, part in result.groupby("zone", sort=False):
        part = part.dropna(subset=["ci_actual", "ci_baseline"])
        model, baseline = mae(part["ci_actual"], part["ci_g_kwh"]), mae(part["ci_actual"], part["ci_baseline"])
        rows.append({"zone": zone, "hours": len(part), "mean_ci": part["ci_actual"].mean(),
                     "mae_baseline": baseline, "mae_model": model, "better_by_pct": 100 * (1 - model / baseline)})
    return pd.DataFrame(rows).round(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30, help="number of newest days to forecast")
    args = parser.parse_args()

    grid = load_grid()
    result = backtest(grid, args.days)
    result.to_parquet(FORECAST_PATH, index=False)
    kind = "MOCK" if result["is_mock"].any() else "REAL"
    print(f"Forecast from {kind} data written to {FORECAST_PATH}: {result['ts'].min()} to {result['ts'].max()}")
    print("Mean absolute error in g CO2e/kWh (lower is better):")
    print(scores(result).to_string(index=False))


if __name__ == "__main__":
    main()
