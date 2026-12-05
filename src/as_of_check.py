"""Check the forecast test with the data as it was at each decision time.

The test in src/forecast.py uses the newest version of the generation data. A live system has only the
values that were in the API at the time of the plan. Some values come late. Some are corrected later.

The Rebase Grid API has the parameter `as_of`: it gives each value as the API had it at a past time.
This file reads the generation with `as_of` for each decision time of the test. Then it makes the
forecast of each test day three times, with different carbon inputs:

    newest    the newest version of the data (this is the normal test)
    as_of     the data as it was at the decision time
    checked   the same, but an hour is used only if every fuel has all its values

Run:  python -m src.as_of_check                  (all zones, the 30 newest test days)
      python -m src.as_of_check --zones PL FR

It needs data/grid.parquet and data/mix.parquet. `python -m src.build_grid` makes them.
The first run makes 1,800 requests to the API. With no API key this takes about 100 minutes.
Every answer is saved in data/cache/, so a second run takes less than one minute.
The results are in docs/research/L3.md (finding 3).
"""

import argparse

import numpy as np
import pandas as pd

from src.baseline import mae
from src.build_grid import GENERATION, MIX_PATH, carbon_intensity, load_emission_factors
from src.contracts import ZONES, load_grid
from src.forecast import FEATURES, LATENCY_H, MIN_TRAIN_HOURS, fit, planned_days, zone_features
from src.rebase import PROVIDER, get_json, list_series

HOUR = pd.Timedelta(hours=1)
KNOWN_HOURS = 24                        # the carbon inputs of the model come from the 24 newest known hours
READ_HOURS = LATENCY_H + KNOWN_HOURS    # so we read this many hours before each decision time
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
POINT_COLUMNS = ["decision", "fuel", "valid_time", "value"]
INPUTS = ["newest", "as_of", "checked"]


def read_as_of(zone: str, decision: pd.Timestamp) -> pd.DataFrame:
    """Return the generation values of the hours before `decision`, as the API had them at that time."""
    names = list_series(zone)
    names = names[(names["provider"] == PROVIDER) & names["name"].str.startswith(GENERATION)]["name"]
    params = {"provider": PROVIDER, "start": (decision - READ_HOURS * HOUR).strftime(TIME_FORMAT),
              "end": decision.strftime(TIME_FORMAT), "as_of": decision.strftime(TIME_FORMAT)}
    parts = []
    for name in names:
        points = pd.DataFrame(get_json(f"/entities/{zone}/timeseries/{name}/values", params).get("points", []))
        if not points.empty:
            parts.append(pd.DataFrame({"decision": decision, "fuel": name.removeprefix(GENERATION),
                                       "valid_time": pd.to_datetime(points["valid_time"], utc=True),
                                       "value": points["value"].astype(float)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=POINT_COLUMNS)


def read_days(zone: str, decisions: pd.DatetimeIndex) -> pd.DataFrame:
    """Return the values of read_as_of() for all `decisions` in one table."""
    points = pd.concat([read_as_of(zone, decision) for decision in decisions], ignore_index=True)
    without_values = decisions.difference(points["decision"])
    if len(without_values):   # such a day would be missing in all counts, and nobody would see it
        raise ValueError(f"{zone}: the API has no generation values for the decision time(s) "
                         + ", ".join(f"{decision:%Y-%m-%d %H:%M}" for decision in without_values))
    return points


def known_carbon(points: pd.DataFrame, history: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Return the carbon intensity of the newest known hours, as it was at each decision time.

    `points`: the values of one zone from read_as_of(), for all decision times.
    `history`: the newest version of the generation of the zone: hours (rows) x fuels (columns).
    The result has one row for each decision time and each hour that the model uses. Columns:
        decision, ts
        as_of      carbon intensity from the values that the API had at the decision time
        complete   True if every fuel had all its values for this hour
    """
    points = points.assign(ts=points["valid_time"].dt.floor("h"))
    counts = points.groupby(["decision", "ts", "fuel"]).size().unstack("fuel")   # values of each fuel in each hour
    age_h = (counts.index.get_level_values("decision") - counts.index.get_level_values("ts")) / HOUR
    in_time = counts[(age_h >= LATENCY_H) & (age_h < READ_HOURS)]
    # A complete hour has 4 values of a fuel with quarter-hour data, and 1 value of a fuel with hourly data.
    full = in_time.mode().iloc[0]
    # Some fuels report only now and then. We ask only for the fuels that are there in 9 of 10 hours.
    regular = in_time.columns[in_time.notna().sum() >= 0.9 * points["decision"].nunique() * KNOWN_HOURS]

    rows = []
    for decision, part in points.groupby("decision"):
        known = pd.date_range(decision - (READ_HOURS - 1) * HOUR, decision - LATENCY_H * HOUR, freq="h")
        # What a live system has at the decision time: the history, and the newest hours as they were then.
        newest_hours = part.pivot_table(index="ts", columns="fuel", values="value").clip(lower=0)   # mean of each hour
        seen = pd.concat([history[history.index < decision - READ_HOURS * HOUR], newest_hours])
        hour_counts = counts.xs(decision, level="decision").reindex(known)[regular]
        rows.append(pd.DataFrame({
            "decision": decision,
            "ts": known,
            "as_of": carbon_intensity(seen, factors).reindex(known).to_numpy(),
            "complete": hour_counts.eq(full[regular]).all(axis=1).to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def with_inputs(test: pd.DataFrame, seen: pd.Series, ci_newest: pd.Series) -> pd.DataFrame:
    """Return the rows of one test day with the carbon inputs that a live system has.

    `seen`: the carbon intensity of the known hours, as it was at the decision time. NaN = not known.
    `ci_newest`: the newest version of the carbon intensity, for hours that are older than the known hours.
    The rules are the rules of zone_features(). One rule is new: if a known hour has no value,
    we use the same hour one more day back, and the newest hour that has a value.
    """
    lag = pd.to_timedelta(24 * np.ceil((test["horizon_h"] + LATENCY_H) / 24), unit="h")   # whole days back, until known
    same_hour = seen.reindex(test.index - lag).to_numpy()
    one_more_day_back = ci_newest.reindex(test.index - lag - pd.Timedelta(days=1)).to_numpy()
    with_value = seen.dropna()
    return test.assign(
        ci_same_hour=np.where(np.isnan(same_hour), one_more_day_back, same_hour),
        ci_last_day=with_value.mean() if len(with_value) >= KNOWN_HOURS // 2 else np.nan,
        ci_last=with_value.iloc[-1] if len(with_value) else np.nan,
    )


def retest(features: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Forecast each test day of one zone three times: with each kind of carbon inputs (column `inputs`).

    The model of a day is the same for the three forecasts. Only the inputs of the test day change.
    """
    parts = []
    for decision, day in known.groupby("decision"):
        train = features[features.index <= decision - LATENCY_H * HOUR]
        test = features[(features["made_at"] == decision) & features["price"].notna()]
        if test.empty or train["ci_actual"].notna().sum() < MIN_TRAIN_HOURS:
            continue
        model = fit(train)
        day = day.set_index("ts")
        versions = {
            "newest": test,
            "as_of": with_inputs(test, day["as_of"], features["ci_actual"]),
            "checked": with_inputs(test, day["as_of"].where(day["complete"]), features["ci_actual"]),
        }
        parts += [rows.assign(ci_g_kwh=model.predict(rows[FEATURES]), inputs=name) for name, rows in versions.items()]
    return pd.concat(parts)


def errors(result: pd.DataFrame) -> dict:
    """Return the mean absolute error of the simple rule and of the model, for each kind of inputs (g CO2e/kWh).

    Only the hours that have a value with all three kinds of inputs are counted, so the errors can be compared.
    """
    result = result.dropna(subset=["ci_actual", "ci_same_hour"])
    in_all = result.groupby(level=0).size() == len(INPUTS)
    result = result[result.index.isin(in_all.index[in_all])]
    row = {"hours": int(in_all.sum())}
    for name in INPUTS:
        part = result[result["inputs"] == name]
        row[f"rule_{name}"] = mae(part["ci_actual"], part["ci_same_hour"])
        row[f"model_{name}"] = mae(part["ci_actual"], part["ci_g_kwh"])
    return row


def completeness(known: pd.DataFrame, ci_newest: pd.Series) -> dict:
    """Return how complete the known hours were at the decision times, and how much the values changed later."""
    change = (known["as_of"] - ci_newest.reindex(known["ts"]).to_numpy()).abs()
    complete_days = known.groupby("decision")["complete"].all()
    return {
        "days": len(complete_days),
        "days_not_complete": int((~complete_days).sum()),
        "hours": len(known),
        "hours_not_complete": int((~known["complete"]).sum()),
        "change_mean": change[known["complete"]].mean(),   # later corrections of the hours that were complete
        "change_max": change[known["complete"]].max(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30, help="number of newest test days")
    parser.add_argument("--zones", nargs="+", default=ZONES, choices=ZONES)
    args = parser.parse_args()

    grid, mix = load_grid(), pd.read_parquet(MIX_PATH)
    data_rows, error_rows = [], []
    for zone in args.zones:
        features = zone_features(grid[grid["zone"] == zone])
        decisions = planned_days(features)[-args.days:]
        print(f"{zone}: reading the generation as it was at {len(decisions)} decision times ...", flush=True)
        history = mix[mix["zone"] == zone].pivot(index="ts", columns="fuel", values="mw")
        known = known_carbon(read_days(zone, decisions), history, load_emission_factors(zone))
        late = known[~known["complete"]].groupby("decision").size()
        print(f"{zone}: days with hours that were not complete:",
              ", ".join(f"{day:%d %b} ({hours} h)" for day, hours in late.items()) or "none", flush=True)
        data_rows.append({"zone": zone, **completeness(known, features["ci_actual"])})
        error_rows.append({"zone": zone, **errors(retest(features, known))})

    print(f"\nThe {KNOWN_HOURS} newest known hours at each decision time. Change = later corrections, g CO2e/kWh:")
    print(pd.DataFrame(data_rows).round(2).to_string(index=False))
    print("\nMean absolute error of the forecast in g CO2e/kWh, for each kind of carbon inputs:")
    print(pd.DataFrame(error_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
