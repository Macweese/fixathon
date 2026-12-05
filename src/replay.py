"""Replay: what would each strategy have cost over the newest days?

Run:  python -m src.replay

For each day in the replay:
1. Customer jobs for the next day arrive at the decision time (16:00 UTC). The jobs are INVENTED.
2. Each strategy picks a site and a start hour for each job. It can only use what was known at
   that time: the day-ahead prices and the carbon forecast.
3. We then add up what really happened: the real prices, the real carbon intensity and the wear.

Each site has a capacity limit. When the best site is full, the job goes to the next best place.
A job adds load to its site. A busy site is hotter, so the next job there causes more wear.
The reference strategy has no capacity limit: it always starts the job at once at the home site.
"""

import argparse
import functools

import numpy as np
import pandas as pd

from src.contracts import DATA_DIR, ZONES, Job, Weights, check_columns, load_forecast, load_grid, load_sites
from src.forecast import hours_of_planned_day
from src.rank import _window_sums, candidates, score
from src.wear import BASE_UTILISATION, wear_per_hour

REPLAY_PATH = DATA_DIR / "replay.parquet"
REFERENCE = "Always Frankfurt, start at once"
OURS = "Price, carbon and wear"
HOME_ZONE = "DE-LU"  # Frankfurt

# Invented workload (assumption). Change these numbers to test a different customer.
JOBS_PER_DAY = 8
JOB_POWER_KW = [25, 50, 100, 150]
JOB_DURATION_H = [2, 4, 6, 8, 12]
JOB_SLACK_H = [0, 4, 8, 12]  # how many hours the customer can wait

# name -> (weights, which carbon values the strategy plans with)
#   "model"    = our forecast        "baseline" = the simple rule        "actual" = the real values
#   (nobody knows the real values in advance; "actual" shows the best possible result)
STRATEGIES = {
    REFERENCE: (None, "model"),
    "Lowest price": (Weights(price=1, carbon=0, wear=0), "model"),
    "Lowest carbon": (Weights(price=0, carbon=1, wear=0), "model"),
    OURS: (Weights(price=1, carbon=1, wear=1), "model"),
    "Lowest carbon, simple forecast": (Weights(price=0, carbon=1, wear=0), "baseline"),
    "Lowest carbon, perfect forecast": (Weights(price=0, carbon=1, wear=0), "actual"),
}
VALUE_COLUMNS = ["cost_eur", "co2_kg", "wear_eur", "wear_kg_co2e"]


def complete_days(forecast: pd.DataFrame, zones=ZONES) -> list[pd.Timestamp]:
    """Return the decision times of the days that have a forecast and real values for every hour and zone."""
    check_columns(forecast, ["made_at", "ci_baseline", "ci_actual"], "forecast table (make it with `python -m src.forecast`)")
    ok = forecast[forecast[["price_eur_mwh", "ci_g_kwh", "ci_baseline", "ci_actual"]].notna().all(axis=1)]
    hours = ok.groupby(["made_at", "zone"])["ts"].nunique().unstack("zone").reindex(columns=list(zones))
    full = hours.eq(hours_of_planned_day(hours.index), axis=0).all(axis=1)
    return list(hours.index[full])


def make_jobs(forecast: pd.DataFrame, days: list[pd.Timestamp], seed: int = 0) -> pd.DataFrame:
    """Return an INVENTED list of customer jobs: JOBS_PER_DAY jobs for each day.

    Each job has a power, a duration and a time window inside the day that it must run in.
    """
    rng = np.random.default_rng(seed)
    day_start = forecast.groupby("made_at")["ts"].min()
    rows = []
    for made_at in days:
        for _ in range(JOBS_PER_DAY):
            duration = int(rng.choice(JOB_DURATION_H))
            slack = int(min(rng.choice(JOB_SLACK_H), 23 - duration))
            earliest = day_start[made_at] + pd.Timedelta(hours=int(rng.integers(0, 23 - duration - slack + 1)))
            rows.append({"made_at": made_at, "power_kw": float(rng.choice(JOB_POWER_KW)), "duration_h": duration,
                         "earliest_start": earliest, "deadline": earliest + pd.Timedelta(hours=duration + slack)})
    jobs = pd.DataFrame(rows)
    jobs.insert(0, "job_id", np.arange(len(jobs)))
    return jobs


def free_capacity(sites: pd.DataFrame) -> dict[str, float]:
    """Return the kW that each site has free for our jobs. Other customers use the rest (assumption)."""
    return {site.zone: site.capacity_kw * (1 - BASE_UTILISATION) for site in sites.itertuples()}


def _busiest_hour(load: np.ndarray, first: np.ndarray, duration: int) -> np.ndarray:
    """Return, for each start position in `first`, the highest load during the job."""
    windows = np.lib.stride_tricks.sliding_window_view(load, duration)
    return windows[first].max(axis=1)


def _no_wear(site, ts, temp_c, load_kw):
    """Used for the shared tables. The wear is added later, because it depends on the load of the site."""
    zeros = np.zeros(len(ts))
    return zeros, zeros


def _hourly(frame: pd.DataFrame, column: str, zones, hours: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Return, for each zone, the values of `column` as an array with one value for each hour."""
    wide = frame.pivot(index="ts", columns="zone", values=column).reindex(hours)
    return {zone: wide[zone].to_numpy(float) if zone in wide else np.full(len(hours), np.nan) for zone in zones}


class Options:
    """All sites and start hours for one job, with the cost and the CO2. The wear is added for each strategy."""

    def __init__(self, table: pd.DataFrame, t0: pd.Timestamp):
        self.table = table
        self.first = ((table["start_ts"] - t0) / pd.Timedelta(hours=1)).to_numpy(int)  # start, in hours after t0
        self.rows = table.groupby("zone", sort=False).indices                          # zone -> row numbers


def choose(options: Options, weights: Weights | None, load: dict, temp: dict, site_rows: dict, job: Job,
           window: slice) -> pd.Series | None:
    """Pick the best site and start hour that still fits. Return None if nothing fits.

    `load` is the load of each site for each hour, before this job. The wear of the job depends on it.
    `weights` = None is the reference strategy: the home site, at once, also when the site is full.
    """
    fits = np.zeros(len(options.table), dtype=bool)
    wear_eur, wear_kg = np.zeros(len(options.table)), np.zeros(len(options.table))
    for zone, rows in options.rows.items():
        site, first = site_rows[zone], options.first[rows]
        fits[rows] = _busiest_hour(load[zone], first, job.duration_h) + job.power_kw <= site["capacity_kw"] + 1e-9
        eur, kg = wear_per_hour(site, None, temp[zone][window], job.power_kw, base_load_kw=load[zone][window])
        wear_eur[rows] = _window_sums(eur, job.duration_h)[first - window.start]
        wear_kg[rows] = _window_sums(kg, job.duration_h)[first - window.start]
    table = options.table.assign(wear_eur=wear_eur, wear_kg_co2e=wear_kg)
    if weights is None:  # the reference: the home site, at the earliest start. It has no capacity limit.
        home = table[table["zone"] == HOME_ZONE].sort_values("start_ts")
        return home.iloc[0] if len(home) else None
    table = table[fits]
    return score(table, weights).iloc[0] if len(table) else None


def replay(grid: pd.DataFrame, forecast: pd.DataFrame, sites: pd.DataFrame, jobs: pd.DataFrame,
           strategies: dict = STRATEGIES) -> pd.DataFrame:
    """Return one row for each job and strategy: where and when it ran, and what it really cost.

    Each strategy has its own copy of the sites. A site starts with the load of the other customers
    (BASE_UTILISATION). Each job that the strategy places there adds load for its hours.
    The wear of a job is counted on top of the load that is at the site when the job is placed.
    """
    frames = {
        "model": forecast[["ts", "zone", "price_eur_mwh", "ci_g_kwh", "temp_c"]],
        "baseline": forecast[["ts", "zone", "price_eur_mwh", "temp_c"]].assign(ci_g_kwh=forecast["ci_baseline"]),
        "actual": grid,
    }
    kinds = {kind for _, kind in strategies.values()} | {"actual"}
    t0 = jobs["earliest_start"].min()
    n_hours = int((jobs["deadline"].max() - t0) / pd.Timedelta(hours=1))
    hours = pd.date_range(t0, periods=n_hours, freq="h")
    zones = list(sites["zone"])
    site_rows = {site["zone"]: site for _, site in sites.iterrows()}
    temp = {kind: _hourly(frames[kind], "temp_c", zones, hours) for kind in kinds}
    load = {name: {zone: np.full(n_hours, BASE_UTILISATION * site_rows[zone]["capacity_kw"]) for zone in zones}
            for name in strategies}

    rows = []
    for _, day_jobs in jobs.groupby("made_at", sort=True):
        # Cut the tables to the hours of this day one time. Then each job reads a small table.
        first_hour, last_hour = day_jobs["earliest_start"].min(), day_jobs["deadline"].max()
        day = {kind: frames[kind][frames[kind]["ts"].between(first_hour, last_hour)] for kind in kinds}
        for row in day_jobs.itertuples(index=False):
            job = Job(row.power_kw, row.duration_h, row.earliest_start, row.deadline)
            window = slice(int((job.earliest_start - t0) / pd.Timedelta(hours=1)),
                           int((job.deadline - t0) / pd.Timedelta(hours=1)))
            options = functools.cache(lambda kind, job=job, day=day: Options(candidates(day[kind], sites, job, _no_wear), t0))
            real = options("actual").table.set_index(["zone", "start_ts"])
            for name, (weights, kind) in strategies.items():
                pick = choose(options(kind), weights, load[name], temp[kind], site_rows, job, window)
                result = {"job_id": row.job_id, "made_at": row.made_at, "strategy": name,
                          "power_kw": row.power_kw, "duration_h": row.duration_h}
                if pick is not None:
                    zone = pick["zone"]
                    first = int((pick["start_ts"] - t0) / pd.Timedelta(hours=1))
                    span = slice(first, first + job.duration_h)
                    # What really happened: the real price, carbon and temperature, and the load before this job.
                    eur, kg = wear_per_hour(site_rows[zone], None, temp["actual"][zone][span], job.power_kw,
                                            base_load_kw=load[name][zone][span])
                    load[name][zone][span] += job.power_kw
                    result |= {"zone": zone, "start_ts": pick["start_ts"]}
                    result |= real.loc[(zone, pick["start_ts"]), ["cost_eur", "co2_kg"]].to_dict()
                    result |= {"wear_eur": float(eur.sum()), "wear_kg_co2e": float(kg.sum())}
                rows.append(result)
    out = pd.DataFrame(rows)
    out["is_mock"] = bool(grid["is_mock"].any() or forecast["is_mock"].any())
    return out


def compared_jobs(placements: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of the jobs that every strategy placed. Only these jobs are compared.

    A job that one strategy could not place (every site was full) is left out for all strategies.
    """
    placed = placements.dropna(subset=["zone"])
    in_all = placed.groupby("job_id")["strategy"].transform("size") == placements["strategy"].nunique()
    return placed[in_all]


def summary(placements: pd.DataFrame, reference: str = REFERENCE) -> pd.DataFrame:
    """Return the totals for each strategy, and the difference to the reference strategy in percent."""
    placed = compared_jobs(placements)
    table = placed.groupby("strategy", sort=False)[VALUE_COLUMNS].sum()
    table.insert(0, "jobs", placed.groupby("strategy", sort=False).size())
    table["total_eur"] = table["cost_eur"] + table["wear_eur"]
    table["total_kg"] = table["co2_kg"] + table["wear_kg_co2e"]
    if reference in table.index:
        for column in ["cost_eur", "co2_kg", "wear_eur", "total_eur", "total_kg"]:
            table[column + "_vs_ref_pct"] = 100 * (table[column] / table.at[reference, column] - 1)
    return table


def site_share(placements: pd.DataFrame) -> pd.DataFrame:
    """Return the share of the job energy (kWh of IT load) that each strategy sent to each site, in percent."""
    placed = compared_jobs(placements)
    energy = (placed["power_kw"] * placed["duration_h"]).groupby([placed["strategy"], placed["zone"]], sort=False).sum()
    share = energy.unstack(fill_value=0.0)
    return (100 * share.div(share.sum(axis=1), axis=0)).reindex(placements["strategy"].unique())


def run(days: int = 30, seed: int = 0) -> pd.DataFrame:
    """Run the replay on the newest `days` complete days of data/forecast.parquet."""
    grid, forecast, sites = load_grid(), load_forecast(), load_sites()
    chosen_days = complete_days(forecast)[-days:]
    jobs = make_jobs(forecast, chosen_days, seed)
    return replay(grid, forecast, sites, jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    placements = run(args.days, args.seed)
    placements.to_parquet(REPLAY_PATH, index=False)
    kind = "MOCK" if placements["is_mock"].any() else "REAL"
    n_days, n_jobs = placements["made_at"].nunique(), placements["job_id"].nunique()
    not_placed = n_jobs - compared_jobs(placements)["job_id"].nunique()
    print(f"Replay on {kind} grid data: {n_days} days, {n_jobs} INVENTED jobs, {not_placed} jobs left out (no free site).")
    pd.set_option("display.width", 250)
    print("\nTotals (EUR, kg CO2e) and difference to the reference in percent:")
    print(summary(placements).round(1).to_string())
    print("\nShare of the job energy at each site, in percent:")
    print(site_share(placements).round(0).to_string())
    print(f"\nWritten to {REPLAY_PATH}")


if __name__ == "__main__":
    main()
