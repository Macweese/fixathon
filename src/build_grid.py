"""Build data/grid.parquet from REAL data: prices and generation (Rebase Grid API), temperature (Open-Meteo).

Run:  python -m src.build_grid --days 90

Carbon intensity of a zone and hour:
    ci = sum(generation of each fuel x its emission factor) / sum(generation of the counted fuels)

Known limit: this counts only the electricity that is made in the zone. Imports are ignored.
"""

import argparse

import pandas as pd

from src.contracts import DATA_DIR, EMISSION_FACTORS_PATH, GRID_COLUMNS, GRID_PATH, ZONES, load_sites
from src.rebase import list_series, read_values
from src.weather import read_temperature

PRICE = "price.day_ahead.day_ahead_auction_price"
GENERATION = "production.realised_output.actual_generation_per_type."
MIX_PATH = DATA_DIR / "mix.parquet"

# An hour whose reported generation is far below normal has missing fuel data. We do not use it.
MIN_SHARE_OF_NORMAL = 0.3


def load_emission_factors(zone: str | None = None) -> pd.DataFrame:
    """Return the emission factor table for one zone, indexed by fuel name.

    Most rows are for all zones. A row with the id of `zone` replaces the row for all zones.
    """
    table = pd.read_csv(EMISSION_FACTORS_PATH, comment="#")
    table = table[table["zone"].isin(["all", zone])]
    own_zone_last = table.sort_values("zone", key=lambda zones: zones != "all", kind="stable")
    return own_zone_last.drop_duplicates("fuel", keep="last").set_index("fuel")


def generation_by_fuel(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Return the mean generation in MW for each hour (rows) and fuel (columns)."""
    names = list_series(zone)
    names = names[(names["provider"] == "entsoe") & names["name"].str.startswith(GENERATION)]["name"]
    columns = {name.removeprefix(GENERATION): read_values(zone, name, start, end).resample("h").mean() for name in names}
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--end", help="first day that is NOT read, for example 2026-12-04. The default is today.")
    args = parser.parse_args()

    grid, mix = build(args.days, pd.Timestamp(args.end, tz="UTC") if args.end else None)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(GRID_PATH, index=False)
    mix.to_parquet(MIX_PATH, index=False)
    print(f"\nREAL data written to {GRID_PATH}: {grid['ts'].min()} to {grid['ts'].max()}")
    print(report(grid).to_string())


if __name__ == "__main__":
    main()
