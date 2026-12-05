"""Shared names and formats. Every other file imports them from here.

The design is in docs/DESIGN.md. This file turns it into table formats, constants and
function signatures. If you change a name here, tell the team: other code is built against it.

The file has three parts:
1. Paths.
2. The idle-GPU router (the new design): tables, constants, small shared formulas, signatures.
3. Names of the first design that the hourly grid table, the carbon forecast and the Titan wear table still use.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


# =============================================================================================
# Part 2: the idle-GPU router (docs/DESIGN.md)
# =============================================================================================

# --- Time ------------------------------------------------------------------------------------
SLOT_MINUTES = 15
SLOT_H = SLOT_MINUTES / 60  # 0.25 h. All times are UTC. `ts` is always the START of a slot.

# --- Zones (ids of the Rebase Grid API) --------------------------------------------------------
ROUTER_ZONES = ["SE-SE1", "SE-SE2", "SE-SE3", "SE-SE4", "NO-NO1", "FI", "DE-LU", "PL"]

# The place where we read the outside temperature of each zone: (city, lat, lon). Sites use these cities.
ZONE_PLACES = {
    "SE-SE1": ("Lulea", 65.58, 22.15),
    "SE-SE2": ("Sundsvall", 62.39, 17.31),
    "SE-SE3": ("Stockholm", 59.33, 18.07),
    "SE-SE4": ("Malmo", 55.60, 13.00),
    "NO-NO1": ("Oslo", 59.91, 10.75),
    "FI": ("Helsinki", 60.17, 24.94),
    "DE-LU": ("Frankfurt", 50.11, 8.68),
    "PL": ("Warsaw", 52.23, 21.01),
}

# --- The period of the demo ---------------------------------------------------------------------
# The slot table covers SLOTS_START (first slot) to SLOTS_END (not included): 30 days of real data.
# Jobs are submitted in the demo week. The days after it give late jobs room to finish.
SLOTS_START = pd.Timestamp("2026-11-04 00:00", tz="UTC")
SLOTS_END = pd.Timestamp("2026-12-04 00:00", tz="UTC")
DEMO_START = pd.Timestamp("2026-11-23 00:00", tz="UTC")  # a Monday
DEMO_END = pd.Timestamp("2026-11-30 00:00", tz="UTC")    # not included

# --- Files -----------------------------------------------------------------------------------
SLOTS_PATH = DATA_DIR / "slots.parquet"            # written by: python -m src.build_grid --slots
JOBS_PATH = DATA_DIR / "jobs.parquet"              # written by: python -m src.schedule (it gives each job its home site)
PLACEMENTS_PATH = DATA_DIR / "placements.parquet"  # written by: python -m src.schedule
RESULTS_PATH = DATA_DIR / "results.json"           # written by: python -m src.schedule
CARBON_PRICE_PATH = DATA_DIR / "carbon_price.json"  # written by: python -m src.carbon_price
BATCHING_PATH = DATA_DIR / "batching.json"          # written by: python -m src.batch_model (the app's screen "Batching")
ROUTER_SITES_PATH = CONFIG_DIR / "router_sites.csv"
FLEET_PATH = CONFIG_DIR / "fleet.csv"
GPU_SPECS_PATH = CONFIG_DIR / "gpu_specs.csv"

# --- Table: slots. One row for each 15-minute slot and zone. ----------------------------------
# spot_eur_mwh  day-ahead price, EUR/MWh (REAL, Rebase). It does NOT include the adder of a site.
# ci_g_kwh      carbon intensity, g CO2e/kWh (REAL, from the generation mix). The mix is hourly
#               in most zones: then the four slots of an hour have the same value.
# temp_c        outside temperature, deg C (REAL, Open-Meteo, hourly, same value for four slots).
#               It is read at one place for each zone. Sites in the same zone share it.
# filled        True if a value in the row was missing (at the source, or dropped by our own check) and we filled the gap.
# There are no gaps and no empty values: each zone has every slot from SLOTS_START to SLOTS_END.
SLOT_COLUMNS = ["ts", "zone", "spot_eur_mwh", "ci_g_kwh", "temp_c", "filled", "is_mock"]

# --- Table: sites. One row for each site. All values except zone, city, lat, lon are ASSUMPTIONS.
# site_type      one of SITE_TYPES
# pue_free       PUE below 8 C outside;  pue_mech  PUE above 18 C outside (see src/pue.py)
# adder_eur_mwh  grid fees and taxes, added to the spot price
# stays_on       True: idle servers stay on. False: the first job on a server pays its idle power too.
SITE_TYPES = ["datacenter", "university", "rig"]
SITE_COLUMNS = ["site", "zone", "city", "lat", "lon", "site_type", "pue_free", "pue_mech",
                "adder_eur_mwh", "stays_on", "is_mock"]

# --- Table: fleet. One row for each GPU card. The whole table is an ASSUMPTION (is_mock = True).
# card          unique id of the card       server   id of its server     site   id of its site
# n_gpus        N: number of cards in that server (the same on every card of the server)
# host_idle_kw, host_active_kw   power of the server WITHOUT its GPUs, idle and at full load, kW
# age_flh       a: effective age in full-load-equivalent hours
# value_eur     V: market value of the card today
FLEET_COLUMNS = ["card", "server", "site", "zone", "card_type", "n_gpus", "host_idle_kw",
                 "host_active_kw", "age_flh", "value_eur", "is_mock"]

# --- Table: gpu_specs. One row for each card type. ---------------------------------------------
# active_kw, idle_kw   power of one card at full load and when idle, kW
# mem_gb               memory of one card
# speed_training       work per hour for training and fine-tuning, H100 = 1.0 (follows FLOP/s)
# speed_inference      work per hour for inference, H100 = 1.0 (follows memory bandwidth)
# precisions           the number formats that the card supports, split by a space: "fp32 fp16 bf16"
# embodied_kg          EC: CO2e to make one card, kg
# source               where the row comes from.
# is_mock              True if a hardware value in the row has no source that we could check.
#                      active_kw (= TDP) and idle_kw (= 10 % of TDP) are ASSUMPTIONS on every row.
GPU_SPEC_COLUMNS = ["card_type", "active_kw", "idle_kw", "mem_gb", "speed_training", "speed_inference",
                    "precisions", "embodied_kg", "source", "is_mock"]
REFERENCE_CARD = "H100"  # work is counted in hours on this card
# REAL: the number of GPUs in the cluster that our jobs come from (Alibaba PAI, 2020). Counted from the file
# pai_machine_spec.csv of the trace. We scale the saving of our small fleet to a fleet of this size.
REAL_CLUSTER_GPUS = 6742

# --- Table: jobs. One row for each job. --------------------------------------------------------
# job_class     one of JOB_CLASSES (simulated labels, see DESIGN.md "Decisions")
# work_h100_h   W: hours that the job takes on its k cards if they are H100s
# k_gpus        k: number of cards. All k cards are in ONE server.
# mem_gb        memory that the job needs on each card
# precision     number format that the job needs, for example "fp16"
# submit_ts     first slot in which the job can start (UTC, on the 15-minute grid)
# deadline_ts   the job must be finished at this time (see deadline_for)
# home_site     site of the owner of the job. The owner's own GPUs are the cards at this site.
# stay_local    True: the data cannot leave the home site
# REAL (from the job trace): the size, the length and the arrival time of a job.
# ASSUMED (our rules, say so on screen): job_class, precision, deadline_ts, home_site, stay_local.
# is_mock is True only if the size, length or arrival time is invented.
JOB_CLASSES = ["training", "fine_tuning", "batch_inference", "online_inference"]
SPEED_COLUMN = {"training": "speed_training", "fine_tuning": "speed_training",
                "batch_inference": "speed_inference", "online_inference": "speed_inference"}
JOB_COLUMNS = ["job", "job_class", "work_h100_h", "k_gpus", "mem_gb", "precision", "submit_ts",
               "deadline_ts", "home_site", "stay_local", "is_mock"]

# --- Table: placements. The result of schedule(): one row for each job. ------------------------
# cards        tuple with the ids of the k cards (use DataFrame.explode("cards") for one row per card)
# start_ts, end_ts   the job runs in one block. end_ts is exact, so the last slot can be partial.
# energy_kwh   electricity that the job adds at the meter (with PUE)
# co2_kg       CO2e of that electricity. ALWAYS shown next to EUR, never hidden inside it.
# elec_eur + carbon_eur + wear_eur + move_eur = total_eur  (J in DESIGN.md)
# fallback     True: no placement met the deadline rule. The job took the placement that finishes first (this can be hours later).
# strategy     one of STRATEGIES
STRATEGIES = ["ours", "operational", "price_only", "carbon_only"]
PLACEMENT_COLUMNS = ["job", "strategy", "site", "zone", "server", "card_type", "cards", "start_ts", "end_ts",
                     "energy_kwh", "co2_kg", "elec_eur", "carbon_eur", "wear_eur", "move_eur", "total_eur",
                     "fallback"]

# --- Carbon price ----------------------------------------------------------------------------
CARBON_PRICE_FALLBACK_EUR_T = 82.16      # EU ETS spot (EU_CARBON_EUR on OilPriceAPI), from DESIGN.md
CARBON_PRICE_FALLBACK_DATE = "2026-11-19"

# --- Unit conversions. Leaving one out gives an error of 1000 times. ---------------------------
MWH_TO_KWH = 1000       # EUR/MWh / 1000 = EUR/kWh
G_TO_T = 1e-6           # g CO2e * 1e-6 = t CO2e   (carbon price is EUR per tonne)
G_TO_KG = 1e-3
KG_TO_T = 1e-3
BOLTZMANN_EV_K = 8.617333e-5  # eV per kelvin

# --- GPU temperature (ASSUMPTION, DESIGN.md does not define it) --------------------------------
# theta_gpu = inlet air temperature + temperature rise of the card at full load.
# Inlet air: a site with free cooling lets the inlet follow the outside air, but keeps it inside
# the range that ASHRAE recommends (18 to 27 C). A site with no free cooling holds one setpoint.
INLET_MIN_C = 18.0       # lower end of the ASHRAE recommended range
INLET_MAX_C = 27.0       # upper end of the ASHRAE recommended range
INLET_APPROACH_C = 10.0  # assumption: inlet air is this much warmer than the outside air
INLET_SETPOINT_C = 22.0  # assumption: inlet air at a site with no free cooling (and in a room at home)
GPU_DELTA_T_C = 45.0     # assumption: a card at full load is this much warmer than its inlet air


@dataclass(frozen=True)
class Params:
    """The numbers of the cost model that are not in a table. All except the carbon price are ASSUMPTIONS."""

    carbon_price_eur_t: float = CARBON_PRICE_FALLBACK_EUR_T  # lambda
    activation_energy_ev: float = 0.7   # E_a of the Arrhenius factor
    theta_ref_c: float = 70.0           # GPU temperature at which one hour ages the card by one hour
    replace_failed: float = 1.0         # rho: 1 = a failed card is replaced, so its manufacturing CO2 counts
    weibull_beta: float | None = None     # beta (shape). None = the value fitted in src/wear_cost.py
    weibull_eta_flh: float | None = None  # eta (scale, full-load hours). None = the value in src/wear_cost.py
    restart_eur: float = 5.0            # C_restart: work lost since the last checkpoint when a card fails
    cycle_eur: float = 0.002            # C_cycle: cost of one start of a job
    move_eur: float = 0.02              # C_move: send the data of a job to a site that is not its home
    move_delay_h: float = 0.5           # transfer time before a moved job can start
    runtime_buffer: float = 1.5         # the deadline is checked against 1.5 x the expected runtime


DEFAULT_PARAMS = Params()  # use this as the default of a `params` argument


def has_free_cooling(pue_free, pue_mech):
    """A site has free cooling if its PUE is lower in cold weather."""
    return np.asarray(pue_free, dtype=float) < np.asarray(pue_mech, dtype=float)


def gpu_temp_c(temp_out_c, free_cooling=True):
    """Return the temperature of a GPU at full load, in deg C (numbers or arrays). ASSUMPTION.

    Free cooling: inlet = outside + 10, kept between 18 and 27. No free cooling: inlet = 22.
    GPU = inlet + 45. So a card is between 63 C (cold day) and 72 C (warm day).
    """
    follow = np.clip(np.asarray(temp_out_c, dtype=float) + INLET_APPROACH_C, INLET_MIN_C, INLET_MAX_C)
    return np.where(free_cooling, follow, INLET_SETPOINT_C) + GPU_DELTA_T_C


def duration_h(work_h100_h, speed):
    """D = W / speed: hours that a job takes on a card type. `speed` is the SPEED_COLUMN of its class."""
    return np.asarray(work_h100_h, dtype=float) / np.asarray(speed, dtype=float)


def slots_needed(duration_hours):
    """Number of 15-minute slots that a run touches. The last slot can be partial."""
    return np.ceil(np.asarray(duration_hours, dtype=float) / SLOT_H - 1e-9).astype(int)


def deadline_for(job_class: str, submit_ts: pd.Timestamp, trace_duration_h: float) -> pd.Timestamp:
    """The deadline rule of DESIGN.md (an ASSUMPTION). `trace_duration_h` is the runtime in the job trace.

    training, fine_tuning:  submit + max(4 x duration, 24 h)
    batch_inference:        submit + 24 h
    online_inference:       the tightest deadline: submit + 1.5 x duration in the trace. On the card of the
                            trace it cannot wait. On a faster card it has a little room.
    """
    if job_class in ("training", "fine_tuning"):
        return submit_ts + pd.Timedelta(hours=max(4 * trace_duration_h, 24))
    if job_class == "batch_inference":
        return submit_ts + pd.Timedelta(hours=24)
    if job_class == "online_inference":
        return submit_ts + pd.Timedelta(hours=Params.runtime_buffer * trace_duration_h)
    raise ValueError(f"Unknown job class {job_class!r}. Use one of {JOB_CLASSES}.")


def meets_deadline(start_ts, duration_hours, deadline_ts, params: Params = DEFAULT_PARAMS):
    """Hard rule: start + 1.5 x runtime <= deadline. Works on arrays.

    `start_ts` is the time at which the job starts on the cards. For a moved job the data must arrive
    first: it cannot start before submit + `move_delay_h`. The scheduler checks that part.
    """
    hours = params.runtime_buffer * np.asarray(duration_hours, dtype=float)
    return start_ts + pd.to_timedelta(hours, unit="h") <= deadline_ts


def supports_precision(card_precisions: str, job_precision: str) -> bool:
    """True if the card type has the number format that the job needs."""
    return job_precision in card_precisions.split()


def _load(path: Path, columns: list[str], name: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, comment="#")
    check_columns(df, columns, name)
    return df


def batching_file() -> Path | None:
    """Return the result file of the batch scheduler: your own run in data/, else the saved copy. None if there is none."""
    for folder in (DATA_DIR, SAVED_DIR):
        if (folder / BATCHING_PATH.name).exists():
            return folder / BATCHING_PATH.name
    return None


def data_folder() -> Path | None:
    """Return the folder with the hourly grid and the carbon forecast: your own build in data/, else saved_data/.

    The batch scheduler (src/scheduler.py) reads these two files. Return None if no folder has both.
    """
    for folder in (DATA_DIR, SAVED_DIR):
        if (folder / GRID_PATH.name).exists() and (folder / FORECAST_PATH.name).exists():
            return folder
    return None


def router_folder() -> Path | None:
    """Return the folder with the router files: your own build in data/, else the saved copy in saved_data/.

    Return None if no folder has the slot table and the results.
    """
    for folder in (DATA_DIR, SAVED_DIR):
        if all((folder / path.name).exists() for path in (SLOTS_PATH, PLACEMENTS_PATH, RESULTS_PATH, JOBS_PATH)):
            return folder
    return None


def load_slots(path: Path = SLOTS_PATH) -> pd.DataFrame:
    """Read the 15-minute slot table."""
    return _load(path, SLOT_COLUMNS, "slot table")


def load_router_sites(path: Path = ROUTER_SITES_PATH) -> pd.DataFrame:
    """Read the site table of the router. Its PUE, adder and stays_on values are assumptions."""
    return _load(path, SITE_COLUMNS, "router site table")


def load_fleet(path: Path = FLEET_PATH) -> pd.DataFrame:
    """Read the fleet table: one row for each card. The fleet is invented."""
    return _load(path, FLEET_COLUMNS, "fleet table")


def load_gpu_specs(path: Path = GPU_SPECS_PATH) -> pd.DataFrame:
    """Read the card type table."""
    return _load(path, GPU_SPEC_COLUMNS, "GPU spec table")


def load_jobs(path: Path = JOBS_PATH) -> pd.DataFrame:
    """Read the job table."""
    return _load(path, JOB_COLUMNS, "job table")


def load_placements(path: Path = PLACEMENTS_PATH) -> pd.DataFrame:
    """Read the placement table: one row for each job and strategy."""
    return _load(path, PLACEMENT_COLUMNS, "placement table")


# --- Function signatures. Build each one in the named file, with exactly these names. -----------
#
# src/pue.py
#   pue_site(pue_free, pue_mech, temp_c) -> array
#       pue_free below 8 C, pue_mech above 18 C, a straight line between them.
#
# src/carbon_price.py
#   carbon_price() -> dict {"eur_t": float, "date": "YYYY-MM-DD", "is_fallback": bool}
#
# src/wear_cost.py
#   aging_factor(theta_gpu_c, params=DEFAULT_PARAMS) -> array
#       AF = exp(E_a / k_B * (1 / theta_ref - 1 / theta)), temperatures in KELVIN inside the function.
#   WEIBULL_BETA, WEIBULL_ETA_FLH: one shape and one scale for all card types, both fitted to the Titan data.
#   added_hazard(age_flh, aged_hours, eta_flh=WEIBULL_ETA_FLH, beta=WEIBULL_BETA) -> array
#       dH = ((a + aged_hours) / eta) ** beta - (a / eta) ** beta.  aged_hours = sum over slots of AF * hours.
#   wear_eur(added_hazard, value_eur, embodied_kg, params=DEFAULT_PARAMS) -> array, one value for each card
#       = dH * (V + C_restart + rho * lambda * EC / 1000).
#       The wear of a job is the sum over its k cards + C_cycle (the job runs in one block: one start).
#
# src/cost.py
#   job_power_kw(k_gpus, card, spec, server_was_off) -> float
#       dP = k (P_act - P_idle) + k / N (P_host_act - P_host_idle) + [server was off] F,
#       F = P_host_idle + N * P_idle.  Simplification: the job that wakes the server pays all of F (m = 1).
#   site_slot_price(sites, slots, params) -> (array [site, slot], array [site, slot])
#       EUR per kWh of IT load, electricity part and carbon part:
#       PUE(temp) * (spot + adder) / 1000   and   PUE(temp) * lambda * ci * 1e-6.
#       The scheduler takes a cumulative sum of these over the slots.
#   cost(job, cards, start_ts, sites, specs, slots, params=DEFAULT_PARAMS, server_was_off=False) -> dict
#       `job` is one row of the job table, `cards` the k rows of the fleet table. Returns the cost
#       columns of PLACEMENT_COLUMNS: end_ts, energy_kwh, co2_kg, elec_eur, carbon_eur, wear_eur,
#       move_eur, total_eur. This is the slow, clear version. The scheduler must give the same numbers.
#
# src/schedule.py
#   schedule(jobs, fleet, sites, specs, slots, params=DEFAULT_PARAMS, strategy="ours") -> placements table
#       strategy "ours":         cheapest total_eur over every site, card type and start slot
#                "operational":  each job starts at once, at its home site, on the owner's cards
#                "price_only":   lowest elec_eur          "carbon_only":  lowest co2_kg
#       Every strategy obeys the hard rules: memory, precision, k free cards on one server,
#       deadline, stay_local, one block, one site. Costs are always reported with the full model.
#
# src/capacity.py
#   capacity_impact(jobs, fleet, sites, specs, slots, params=DEFAULT_PARAMS) -> dict
#       {"gpus_alone": int, "gpus_pooled": int, "gpus_not_bought": int, "embodied_kg_avoided": float}
#       gpus_alone:  new cards that the owners must buy to meet every deadline on their own hardware.
#       gpus_pooled: the same with pooling and time shifting. A new card is a REFERENCE_CARD.


# =============================================================================================
# Part 3: names of the first design. The hourly grid table, the carbon forecast and the Titan wear table still use them.
# Do not use them in new code.
# =============================================================================================

# Zone ids are the ids of the Rebase Grid API.
ZONES = ["SE-SE3", "NO-NO1", "FR", "DE-LU", "PL"]

# One row for each hour and zone. `ts` is the start of the hour, in UTC.
GRID_COLUMNS = ["ts", "zone", "price_eur_mwh", "ci_g_kwh", "temp_c", "is_mock"]

# Same idea, but the values were made `horizon_h` hours before `ts`.
FORECAST_COLUMNS = ["ts", "zone", "price_eur_mwh", "ci_g_kwh", "horizon_h", "is_mock"]

SITES_COLUMNS = ["zone", "city", "lat", "lon", "base_pue", "fleet_age_years", "capacity_kw"]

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


def load_sites(path: Path = SITES_PATH) -> pd.DataFrame:
    """Read the site table. The values for PUE, age and capacity are assumptions."""
    df = pd.read_csv(path, comment="#")
    check_columns(df, SITES_COLUMNS, "site table")
    return df
