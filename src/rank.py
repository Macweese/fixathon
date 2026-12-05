"""The ranker: compare every site and every start hour for one job.

This is plain arithmetic, not machine learning. The models are in the forecast and in the wear model.

For each site and start hour:
    energy   = IT power x PUE, for each hour of the job           [kWh]
    cost_eur = sum of energy x price                              [EUR]
    co2_kg   = sum of energy x carbon intensity                   [kg CO2e]
    wear     = from the wear model                                [EUR and kg CO2e]
Then each factor is scaled to 0..1 and combined with the weights. The lowest score is the best.
"""

import numpy as np
import pandas as pd

from src.contracts import RANK_COLUMNS, Job, Weights, check_columns, load_forecast, load_sites
from src.pue import pue
from src.wear import BASE_UTILISATION, wear_per_hour

# PLACEHOLDER wear numbers. They are the same for all sites, so wear does not change the ranking.
# `rank()` uses the real wear model in src/wear.py. `wear_v0` is kept for tests and comparisons.
WEAR_EUR_PER_KWH_V0 = 0.01
WEAR_KG_PER_KWH_V0 = 0.02


def wear_v0(site: pd.Series, ts: pd.DatetimeIndex, temp_c: np.ndarray, load_kw: float):
    """Placeholder wear model: a fixed amount for each kWh of IT load.

    A wear model takes one site and the hours of the window, and returns two arrays:
    the wear in EUR and in kg CO2e that one hour of the job causes in each of those hours.
    """
    n = len(ts)
    return np.full(n, WEAR_EUR_PER_KWH_V0 * load_kw), np.full(n, WEAR_KG_PER_KWH_V0 * load_kw)


def _window_sums(values: np.ndarray, width: int) -> np.ndarray:
    """Sum of each run of `width` values in a row. Result i is values[i] + ... + values[i+width-1]."""
    values = np.asarray(values, dtype=float)
    missing = np.isnan(values)
    total = np.concatenate([[0.0], np.cumsum(np.where(missing, 0.0, values))])
    gaps = np.concatenate([[0], np.cumsum(missing)])
    sums = total[width:] - total[:-width]
    # A window that has a missing value gets no result (NaN). Other windows are not affected.
    return np.where(gaps[width:] - gaps[:-width] > 0, np.nan, sums)


def candidates(frame: pd.DataFrame, sites: pd.DataFrame, job: Job, wear_fn=wear_v0) -> pd.DataFrame:
    """Return one row for each site and possible start hour, with the cost, CO2 and wear of the job.

    `frame` has the columns ts, zone, price_eur_mwh, ci_g_kwh and (optional) temp_c.
    """
    check_columns(frame, ["ts", "zone", "price_eur_mwh", "ci_g_kwh"], "price and carbon table")
    hours = pd.date_range(job.earliest_start, job.deadline, freq="h", inclusive="left")
    if len(hours) < job.duration_h:
        raise ValueError("The time window is shorter than the job.")

    rows = []
    for site in sites.itertuples(index=False):
        zone_frame = frame[frame["zone"] == site.zone].set_index("ts").reindex(hours)
        temp = zone_frame["temp_c"].to_numpy(float) if "temp_c" in zone_frame else np.full(len(hours), np.nan)
        site_pue = pue(site.base_pue, np.nan_to_num(temp, nan=-99.0))  # no temperature: base PUE
        energy_kwh = job.power_kw * site_pue  # for each hour

        wear_eur, wear_kg = wear_fn(pd.Series(site._asdict()), hours, temp, job.power_kw)
        cost = energy_kwh * zone_frame["price_eur_mwh"].to_numpy(float) / 1000  # EUR/MWh -> EUR/kWh
        co2 = energy_kwh * zone_frame["ci_g_kwh"].to_numpy(float) / 1000        # g -> kg

        rows.append(
            pd.DataFrame(
                {
                    "zone": site.zone,
                    "start_ts": hours[: len(hours) - job.duration_h + 1],
                    "cost_eur": _window_sums(cost, job.duration_h),
                    "co2_kg": _window_sums(co2, job.duration_h),
                    "wear_eur": _window_sums(wear_eur, job.duration_h),
                    "wear_kg_co2e": _window_sums(wear_kg, job.duration_h),
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    # A window with a missing hour has no result. Drop it: we do not guess.
    return out.dropna(subset=["cost_eur", "co2_kg"]).reset_index(drop=True)


def has_room(sites: pd.DataFrame, power_kw: float) -> pd.Series:
    """Return True for each site that has enough free capacity for the job.

    The load of the other customers is the column `base_load_kw`. If the table does not have it,
    we assume that they use BASE_UTILISATION of each site.
    """
    base_load = sites["base_load_kw"] if "base_load_kw" in sites else BASE_UTILISATION * sites["capacity_kw"]
    return base_load + power_kw <= sites["capacity_kw"] + 1e-9  # 1e-9: 500 x 0.9 is not exactly 450 in a computer


def _scale(values: pd.Series) -> pd.Series:
    """Scale to 0..1 (0 = best). If all values are equal, every site gets 0."""
    span = values.max() - values.min()
    # Values that differ only by rounding noise (for example 1e-13) are equal. Without this check,
    # the noise would be stretched to the full range 0..1 and would decide the ranking.
    if not span > 1e-9 * values.abs().max():
        return values * 0.0
    return (values - values.min()) / span


def score(table: pd.DataFrame, weights: Weights) -> pd.DataFrame:
    """Add the `score` column and sort, best first."""
    total = weights.price + weights.carbon + weights.wear
    if total <= 0:
        raise ValueError("At least one weight must be more than zero.")
    out = table.copy()
    out["score"] = (
        weights.price * _scale(out["cost_eur"])
        + weights.carbon * _scale(out["co2_kg"])
        + weights.wear * _scale(out["wear_eur"])
    ) / total
    return out.sort_values("score", kind="stable").reset_index(drop=True)[RANK_COLUMNS]


def rank(job: Job, weights: Weights, frame: pd.DataFrame | None = None, sites: pd.DataFrame | None = None,
         wear_fn=None) -> pd.DataFrame:
    """Rank all sites and start hours for a job. The first row is the recommendation.

    `wear_fn` is the wear model. The default is the model from the Titan GPU data.
    A site that does not have enough free capacity for the job is left out.
    """
    wear_fn = wear_per_hour if wear_fn is None else wear_fn
    frame = load_forecast() if frame is None else frame
    sites = load_sites() if sites is None else sites
    sites = sites[has_room(sites, job.power_kw)]
    if sites.empty:
        raise ValueError("No site has enough free capacity for this job.")
    return score(candidates(frame, sites, job, wear_fn), weights)
