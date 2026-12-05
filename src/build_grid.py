"""Build data/grid.parquet from REAL data: prices and generation (Rebase Grid API), temperature (Open-Meteo).

Run:  python -m src.build_grid --days 90      (the old hourly grid table)
      python -m src.build_grid --slots        (the 15-minute slot table of the router)

Carbon intensity of a zone and hour:
    ci = sum(generation of each fuel x its emission factor) / sum(generation of the counted fuels)

Known limit: this counts only the electricity that is made in the zone. Imports are ignored.
"""

import argparse

import numpy as np
import pandas as pd

from src.contracts import (
    DATA_DIR,
    EMISSION_FACTORS_PATH,
    GRID_COLUMNS,
    GRID_PATH,
    ROUTER_ZONES,
    SAVED_DIR,
    SLOT_COLUMNS,
    SLOT_MINUTES,
    SLOTS_END,
    SLOTS_PATH,
    SLOTS_START,
    ZONE_PLACES,
    ZONES,
    load_sites,
)
from src.rebase import list_series, read_values
from src.weather import read_temperature

PRICE = "price.day_ahead.day_ahead_auction_price"
GENERATION = "production.realised_output.actual_generation_per_type."
MIX_PATH = DATA_DIR / "mix.parquet"

# An hour whose reported generation is far below normal has missing fuel data. We do not use it.
MIN_SHARE_OF_NORMAL = 0.3

# The slot table.
SLOT = pd.Timedelta(minutes=SLOT_MINUTES)
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
MAX_SHORT_GAP = pd.Timedelta(hours=3)  # a gap up to this length is filled from the values next to it


def load_emission_factors(zone: str | None = None) -> pd.DataFrame:
    """Return the emission factor table for one zone, indexed by fuel name.

    Most rows are for all zones. A row with the id of `zone` replaces the row for all zones.
    """
    table = pd.read_csv(EMISSION_FACTORS_PATH, comment="#")
    table = table[table["zone"].isin(["all", zone])]
    own_zone_last = table.sort_values("zone", key=lambda zones: zones != "all", kind="stable")
    return own_zone_last.drop_duplicates("fuel", keep="last").set_index("fuel")


def read_whole_period(zone: str, name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Return one time series from start to end. Use this in place of read_values for a long period.

    The API can cut a long range. So if the answer stops more than 3 hours before `end`, we ask
    again for the rest. If the second answer has nothing new, the source has no later values.
    """
    values = read_values(zone, name, start, end)
    while not values.empty and values.index.max() < end - MAX_SHORT_GAP:
        last = values.index.max()
        print(f"  {zone} {name}: the answer stops at {last}. Asking for the rest ...")
        rest = read_values(zone, name, last, end)
        rest = rest[rest.index > last]
        if rest.empty:
            break
        values = pd.concat([values, rest])
    return values


def generation_by_fuel(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Return the mean generation in MW for each hour (rows) and fuel (columns)."""
    names = list_series(zone)
    names = names[(names["provider"] == "entsoe") & names["name"].str.startswith(GENERATION)]["name"]
    columns = {name.removeprefix(GENERATION): read_whole_period(zone, name, start, end).resample("h").mean() for name in names}
    return pd.DataFrame(columns).clip(lower=0)


def carbon_intensity(generation: pd.DataFrame, factors: pd.DataFrame) -> pd.Series:
    """Return gram CO2e per kWh for each hour, from the generation mix."""
    unknown = sorted(set(generation.columns) - set(factors.index))
    if unknown:
        raise ValueError(f"No emission factor for {unknown}. Add them to config/emission_factors.csv.")
    counted = [fuel for fuel in generation.columns if factors.at[fuel, "in_mix"] == 1]
    mix = generation[counted]
    total = mix.sum(axis=1, min_count=1)
    emissions = (mix * factors.loc[counted, "g_co2e_kwh"]).sum(axis=1, min_count=1)
    ci = emissions / total
    return ci.where(total >= MIN_SHARE_OF_NORMAL * total.median()).rename("ci_g_kwh")


def build(days: int, end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (grid table, generation mix table) for all zones."""
    end = (end or pd.Timestamp.now(tz="UTC").floor("D")) - pd.Timedelta(hours=1)  # last full day
    start = end.floor("D") - pd.Timedelta(days=days - 1)
    hours = pd.date_range(start, end, freq="h")
    sites = load_sites().set_index("zone")

    grid_parts, mix_parts = [], []
    for zone in ZONES:
        print(f"{zone}: reading price, generation and temperature ...")
        price = read_values(zone, PRICE, start, end).resample("h").mean()
        generation = generation_by_fuel(zone, start, end)
        temp = read_temperature(sites.at[zone, "lat"], sites.at[zone, "lon"], start, end)
        part = pd.DataFrame(
            {
                "zone": zone,
                "price_eur_mwh": price.reindex(hours),
                "ci_g_kwh": carbon_intensity(generation, load_emission_factors(zone)).reindex(hours),
                "temp_c": temp.reindex(hours),
                "is_mock": False,
            },
            index=hours,
        )
        grid_parts.append(part.rename_axis("ts").reset_index())
        mix = generation.reindex(hours).rename_axis("ts").reset_index().melt("ts", var_name="fuel", value_name="mw")
        mix.insert(1, "zone", zone)
        mix_parts.append(mix.dropna(subset=["mw"]))
    return pd.concat(grid_parts, ignore_index=True)[GRID_COLUMNS], pd.concat(mix_parts, ignore_index=True)


def report(grid: pd.DataFrame) -> pd.DataFrame:
    """Return a small table for each zone: rows, missing values and mean values."""
    return grid.groupby("zone").agg(
        hours=("ts", "size"),
        price_missing=("price_eur_mwh", lambda s: int(s.isna().sum())),
        ci_missing=("ci_g_kwh", lambda s: int(s.isna().sum())),
        temp_missing=("temp_c", lambda s: int(s.isna().sum())),
        price_mean=("price_eur_mwh", "mean"),
        ci_mean=("ci_g_kwh", "mean"),
        temp_mean=("temp_c", "mean"),
    ).round(1)


# --- The 15-minute slot table of the router (SLOT_COLUMNS in src/contracts.py) ---------------------


def time_step(values: pd.Series) -> pd.Timedelta:
    """Return the native time step of a series: the most common time between two values."""
    steps = values.index.to_series().diff().dropna()
    if steps.empty:
        raise ValueError("A series with fewer than two values has no time step.")
    return steps.mode().iloc[0]


def fill_gaps(values: pd.Series, method: str) -> tuple[pd.Series, pd.Series]:
    """Fill the empty values of a series that has one row for each time step (15 minutes or 1 hour).

    A gap of up to 3 hours is filled from the values next to it:
    `method` "interpolate" draws a straight line in time, `method` "ffill" repeats the last value.
    A longer gap gets the value of the same time one day earlier.
    A short gap with no value on one side (at the start or the end) also uses the day before.
    Return (the filled series, a series that is True where the value was empty).
    A value stays empty if no earlier day has it. The caller must check that.
    """
    step = values.index[1] - values.index[0]
    was_empty = values.isna()
    gap_number = (was_empty != was_empty.shift()).cumsum()         # the same number for a run of rows
    gap_rows = was_empty.groupby(gap_number).transform("size")     # the length of that run
    is_short = was_empty & (gap_rows <= MAX_SHORT_GAP // step)
    if method == "interpolate":
        from_neighbours = values.interpolate(method="time", limit_area="inside")
    elif method == "ffill":
        from_neighbours = values.ffill()
    else:
        raise ValueError(f"Unknown method {method!r}. Use 'interpolate' or 'ffill'.")
    filled = values.where(~is_short, from_neighbours)
    # Rows with the same place in the day are one group. Forward fill inside a group = take the day before.
    place_in_day = np.arange(len(values)) % (DAY // step)
    filled = filled.groupby(place_in_day).ffill()
    return filled, was_empty


def _on_slots(values: pd.Series, slots: pd.DatetimeIndex) -> np.ndarray:
    """Give each 15-minute slot the value of its time step. An hourly value is repeated over four slots."""
    step = values.index[1] - values.index[0]
    return values.reindex(slots.floor(step)).to_numpy()


def zone_slots(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Return (slot table, report numbers) for one zone, from real data."""
    first = start - DAY  # we read one day more, so that a long gap on the first day can use the day before
    slots = pd.date_range(first, end - SLOT, freq=SLOT)
    hours = pd.date_range(first, end - HOUR, freq=HOUR)

    price = read_whole_period(zone, PRICE, first, end)
    if price.empty:
        raise ValueError(f"{zone}: the price series is empty for {first} to {end}. We do not invent it.")
    price_step = time_step(price)
    if price_step not in (SLOT, HOUR):
        raise ValueError(f"{zone}: the price has a time step of {price_step}. We know only 15 minutes and 1 hour.")
    # 15-minute prices stay as they are. Hourly prices keep their hourly rows here and are repeated below.
    price = price[~price.index.duplicated()].reindex(pd.date_range(first, end - price_step, freq=price_step))

    generation = generation_by_fuel(zone, first, end)
    ci = carbon_intensity(generation, load_emission_factors(zone)).reindex(hours)
    _, lat, lon = ZONE_PLACES[zone]
    temp = read_temperature(lat, lon, first, end - HOUR).reindex(hours)

    columns = {"spot_eur_mwh": (price, "interpolate"), "ci_g_kwh": (ci, "ffill"), "temp_c": (temp, "interpolate")}
    table = pd.DataFrame({"ts": slots, "zone": zone})
    was_empty = {}
    for column, (values, method) in columns.items():
        if values.isna().all():
            raise ValueError(f"{zone}: the whole series for {column} is missing. We do not invent it.")
        filled, empty = fill_gaps(values, method)
        table[column] = _on_slots(filled, slots)
        was_empty[column] = _on_slots(empty, slots).astype(bool)
    table["filled"] = np.logical_or.reduce(list(was_empty.values()))
    table["is_mock"] = False

    keep = (table["ts"] >= start).to_numpy()  # drop the extra day
    table = table[keep].reset_index(drop=True)[SLOT_COLUMNS]
    still_empty = table[list(columns)].isna().sum()
    if still_empty.any():
        raise ValueError(f"{zone}: values are still empty after filling, no earlier day has them: "
                         f"{still_empty[still_empty > 0].to_dict()}")
    numbers = {
        "zone": zone,
        "rows": len(table),
        "price_step_min": int(price_step / pd.Timedelta(minutes=1)),
        "filled_rows": int(table["filled"].sum()),
        "price_filled": int(was_empty["spot_eur_mwh"][keep].sum()),
        "ci_filled": int(was_empty["ci_g_kwh"][keep].sum()),
        "temp_filled": int(was_empty["temp_c"][keep].sum()),
        "price_mean": table["spot_eur_mwh"].mean(),
        "ci_mean": table["ci_g_kwh"].mean(),
        "temp_mean": table["temp_c"].mean(),
    }
    return table, numbers


def build_slots_with_report(
    start: pd.Timestamp = SLOTS_START, end: pd.Timestamp = SLOTS_END
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (slot table, report table with one row for each zone). The counts in the report are slots."""
    tables, reports = [], []
    for zone in ROUTER_ZONES:
        print(f"{zone}: reading price, generation and temperature ...", flush=True)
        table, numbers = zone_slots(zone, start, end)
        tables.append(table)
        reports.append(numbers)
    slots = pd.concat(tables, ignore_index=True).sort_values(["zone", "ts"], ignore_index=True)
    return slots[SLOT_COLUMNS], pd.DataFrame(reports).set_index("zone").round(1)


def build_slots(start: pd.Timestamp = SLOTS_START, end: pd.Timestamp = SLOTS_END) -> pd.DataFrame:
    """Return the slot table: one row for each 15-minute slot and zone, sorted by zone and ts, no empty values.

    Price: the native 15-minute values (an hourly price is repeated over its four slots).
    Carbon intensity and temperature: hourly values, repeated over the four slots of the hour.
    A gap at the source is filled (see fill_gaps) and the row gets filled = True.
    """
    return build_slots_with_report(start, end)[0]


def write_slots() -> None:
    """Build the slot table, write it to data/ and saved_data/, and print the report."""
    slots, numbers = build_slots_with_report()
    for path in (SLOTS_PATH, SAVED_DIR / SLOTS_PATH.name):
        path.parent.mkdir(parents=True, exist_ok=True)
        slots.to_parquet(path, index=False)
        print(f"REAL data written to {path}")
    print(f"\n{len(slots)} rows, {slots['ts'].min()} to {slots['ts'].max()}. Counts are 15-minute slots.")
    print("price_step_min = 15: native 15-minute prices. 60: hourly prices, each repeated over four slots.")
    print(numbers.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--end", help="first day that is NOT read, for example 2026-12-04. The default is today.")
    parser.add_argument("--slots", action="store_true", help="build the 15-minute slot table of the router")
    args = parser.parse_args()
    if args.slots:
        write_slots()
        return

    grid, mix = build(args.days, pd.Timestamp(args.end, tz="UTC") if args.end else None)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(GRID_PATH, index=False)
    mix.to_parquet(MIX_PATH, index=False)
    print(f"\nREAL data written to {GRID_PATH}: {grid['ts'].min()} to {grid['ts'].max()}")
    print(report(grid).to_string())


if __name__ == "__main__":
    main()
