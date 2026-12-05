"""Shared names and formats. Every other file imports them from here.

If you change a name here, tell the team: other code is built against it.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # not in Git; scripts create it
CACHE_DIR = DATA_DIR / "cache"    # saved network responses
CONFIG_DIR = ROOT / "config"      # small tables that are in Git
SAVED_DIR = ROOT / "saved_data"   # in Git: a small copy of real data, so the app starts without downloads

GRID_PATH = DATA_DIR / "grid.parquet"
FORECAST_PATH = DATA_DIR / "forecast.parquet"
SITES_PATH = CONFIG_DIR / "sites.csv"
EMISSION_FACTORS_PATH = CONFIG_DIR / "emission_factors.csv"

# Zone ids are the ids of the Rebase Grid API.
ZONES = ["SE-SE3", "NO-NO1", "FR", "DE-LU", "PL"]

# One row for each hour and zone. `ts` is the start of the hour, in UTC.
GRID_COLUMNS = ["ts", "zone", "price_eur_mwh", "ci_g_kwh", "temp_c", "is_mock"]

# Same idea, but the values were made `horizon_h` hours before `ts`.
FORECAST_COLUMNS = ["ts", "zone", "price_eur_mwh", "ci_g_kwh", "horizon_h", "is_mock"]

SITES_COLUMNS = ["zone", "city", "lat", "lon", "base_pue", "fleet_age_years", "capacity_kw"]

# The result of rank(): one row for each site and start hour, best score first.
RANK_COLUMNS = ["zone", "start_ts", "cost_eur", "co2_kg", "wear_eur", "wear_kg_co2e", "score"]


@dataclass(frozen=True)
class Job:
    """A compute job that a customer wants to run."""

    power_kw: float              # IT power of the job
    duration_h: int              # whole hours
    earliest_start: pd.Timestamp  # UTC
    deadline: pd.Timestamp        # UTC; the job must be finished at this time


@dataclass(frozen=True)
class Weights:
    """How important each factor is. Only the ratio between them matters."""

    price: float = 1.0
    carbon: float = 1.0
    wear: float = 1.0


def check_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    """Stop with a clear message if a table does not have the agreed columns."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing the columns {missing}")


def load_grid(path: Path = GRID_PATH) -> pd.DataFrame:
    """Read the hourly grid table."""
    df = pd.read_parquet(path)
    check_columns(df, GRID_COLUMNS, "grid table")
    return df


def load_forecast(path: Path = FORECAST_PATH) -> pd.DataFrame:
    """Read the forecast table."""
    df = pd.read_parquet(path)
    check_columns(df, FORECAST_COLUMNS, "forecast table")
    return df


def data_folder() -> Path | None:
    """Return the folder that the app reads: your own build in data/, else the saved copy in saved_data/.

    Return None if no folder has the grid file and the forecast file. Then the app uses mock data.
    """
    for folder in (DATA_DIR, SAVED_DIR):
        if (folder / GRID_PATH.name).exists() and (folder / FORECAST_PATH.name).exists():
            return folder
    return None


def load_sites(path: Path = SITES_PATH) -> pd.DataFrame:
    """Read the site table. The values for PUE, age and capacity are assumptions."""
    df = pd.read_csv(path, comment="#")
    check_columns(df, SITES_COLUMNS, "site table")
    return df
