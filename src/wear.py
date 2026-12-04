"""The wear model: how many extra GPU failures does a job cause at a site?

REAL DATA: the failure rate of a GPU for each year of age and each cabinet level, learned from
100,889 GPU-years of the Titan supercomputer (see src/titan.py and docs/research/L2.md).

ASSUMPTIONS (invented by us, marked below): how the load and the weather of a data center map
to a Titan cabinet level, the power of one GPU, and the price of one GPU.

Fit the model again with:  python -m src.wear
"""

import functools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from src.contracts import CONFIG_DIR

MODEL_PATH = CONFIG_DIR / "wear_model.json"
AGE_STEP = 0.5        # years: the width of one age group in the training table
MAX_AGE = 4.5         # years: Titan has little data for older GPUs, so we do not go beyond this
HOURS_PER_YEAR = 8760

# --- Assumptions -----------------------------------------------------------------------------
GPU_KW = 1.0               # assumption: IT power for one GPU, with its share of the server
GPU_PRICE_EUR = 25_000     # assumption: price of one modern data center GPU
GPU_EMBODIED_KG = 164      # NVIDIA product carbon footprint: 1,312 kg CO2e for an HGX H100 board with 8 GPUs
BASE_UTILISATION = 0.5     # assumption: share of the site capacity that other customers use
FREE_COOLING_C = 18.0      # assumption: below this outside temperature, the weather adds no heat stress
HOT_C = 35.0               # assumption: at this outside temperature, the heat stress is at its maximum
HAZARD_SCALE = 1.0         # 1.0 = hardware as weak as Titan's. Use less than 1 for more reliable hardware.


# --- Learn the failure rate from the Titan data ---------------------------------------------
def failure_table(gpus: pd.DataFrame) -> pd.DataFrame:
    """Count GPU-years and failures for each age group and cabinet level.

    A GPU that lived 2.3 years gives 0.5 GPU-years to each of the groups 0-0.5, 0.5-1, 1-1.5
    and 1.5-2, and 0.3 GPU-years to the group 2-2.5. If it failed, the failure is in that last group.
    """
    years = gpus["years"].to_numpy(float)
    dead = gpus["dead"].to_numpy(bool)
    parts = []
    for start in np.arange(0, 6, AGE_STEP):
        part = pd.DataFrame(
            {
                "cage": gpus["cage"].to_numpy(),
                "gpu_years": np.clip(years - start, 0, AGE_STEP),
                "failed": dead & (years >= start) & (years < start + AGE_STEP),
            }
        ).groupby("cage", as_index=False).sum()
        part["age"] = start + AGE_STEP / 2
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    return table[table["gpu_years"] > 0].reset_index(drop=True)


def _features(age, level) -> np.ndarray:
    age, level = np.broadcast_arrays(np.asarray(age, dtype=float), np.asarray(level, dtype=float))
    return np.column_stack([age.ravel(), age.ravel() ** 2, level.ravel(), (age * level).ravel()])


def fit(table: pd.DataFrame) -> dict:
    """Fit failures per GPU-year = exp(b0 + b1*age + b2*age^2 + b3*level + b4*age*level)."""
    model = PoissonRegressor(alpha=0, max_iter=5000, tol=1e-10)
    model.fit(_features(table["age"], table["cage"]), table["failed"] / table["gpu_years"], sample_weight=table["gpu_years"])
    return {"intercept": float(model.intercept_), "coef": [float(c) for c in model.coef_]}


def failure_rate(age_years, heat_level, model: dict | None = None) -> np.ndarray:
    """Return the expected failures for each GPU-year, for an age and a heat level (0 = cool, 2 = hot)."""
    model = model or load_model()
    age = np.clip(np.asarray(age_years, dtype=float), 0, MAX_AGE)
    level = np.clip(np.asarray(heat_level, dtype=float), 0, 2)
    return HAZARD_SCALE * np.exp(model["intercept"] + _features(age, level) @ np.asarray(model["coef"]))


@functools.cache
def load_model() -> dict:
    """Read the fitted numbers from config/wear_model.json (in Git, so no download is needed).

    The result is kept in memory, so the file is read only one time.
    """
    return json.loads(MODEL_PATH.read_text())


# --- From a data center to a heat level (assumption) ------------------------------------------
def heat_level(utilisation, temp_c) -> np.ndarray:
    """Map a site to a Titan cabinet level between 0 (coolest) and 2 (hottest).

    ASSUMPTION: a site with a low load in cool weather is like level 0. A site at full load,
    or in hot weather, is like level 2. The Titan data gives the failure rate for each level,
    but this mapping from a data center to a level is our own choice.
    """
    weather = (np.nan_to_num(np.asarray(temp_c, dtype=float), nan=FREE_COOLING_C) - FREE_COOLING_C) / (HOT_C - FREE_COOLING_C)
    return 2 * np.clip(np.maximum(np.asarray(utilisation, dtype=float), weather), 0, 1)


# --- The wear of one job ---------------------------------------------------------------------
def wear_per_hour(site: pd.Series, ts, temp_c, load_kw: float, model: dict | None = None, base_load_kw=None):
    """Return (EUR, kg CO2e) for each hour: the extra expected GPU failures that the job causes.

    The job adds load. More load means more heat, and more heat raises the failure rate of ALL
    GPUs that run at the site, not only the GPUs of this job. We count that difference:
        extra failures = failures with the job - failures without the job
    So the same job causes more wear at a site that is already busy.

    `base_load_kw` is the load that is at the site before the job starts: one number, or one
    number for each hour. If it is not given, we use `site["base_load_kw"]`, and if that is not
    there, we assume that other customers use BASE_UTILISATION of the site.
    """
    model = model or load_model()
    capacity = float(site["capacity_kw"])
    if base_load_kw is None:
        base_load_kw = site["base_load_kw"] if "base_load_kw" in site else BASE_UTILISATION * capacity
    base_load = np.asarray(base_load_kw, dtype=float)
    age = float(site["fleet_age_years"])

    rate_before = failure_rate(age, heat_level(base_load / capacity, temp_c), model)
    rate_after = failure_rate(age, heat_level((base_load + load_kw) / capacity, temp_c), model)
    gpus_before = base_load / GPU_KW
    gpus_after = (base_load + load_kw) / GPU_KW

    extra_failures = (gpus_after * rate_after - gpus_before * rate_before) / HOURS_PER_YEAR
    return extra_failures * GPU_PRICE_EUR, extra_failures * GPU_EMBODIED_KG


def wear(zone: str, ts: pd.Timestamp, load_kw: float, sites: pd.DataFrame | None = None, temp_c: float = np.nan):
    """The function from the plan: wear of one hour of a job at one site, as (EUR, kg CO2e)."""
    from src.contracts import load_sites

    sites = load_sites() if sites is None else sites
    site = sites[sites["zone"] == zone].iloc[0]
    eur, kg = wear_per_hour(site, [ts], [temp_c], load_kw)
    return float(eur[0]), float(kg[0])


# --- Check the model on GPUs that it did not see ----------------------------------------------
def _deviance(failed, expected) -> float:
    """Poisson deviance: how far the expected counts are from the real counts. Lower is better."""
    failed, expected = np.asarray(failed, dtype=float), np.asarray(expected, dtype=float)
    log_term = np.zeros_like(failed)
    np.log(failed / expected, out=log_term, where=failed > 0)
    return float(2 * np.sum(failed * log_term - (failed - expected)))


def evaluate(gpus: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Train on 80 % of the GPUs, test on the other 20 %. Compare three models."""
    in_train = np.random.default_rng(seed).random(len(gpus)) < 0.8
    train, test = failure_table(gpus[in_train]), failure_table(gpus[~in_train])

    full = fit(train)
    full_expected = np.exp(full["intercept"] + _features(test["age"], test["cage"]) @ np.asarray(full["coef"])) * test["gpu_years"]

    age_only = PoissonRegressor(alpha=0, max_iter=5000, tol=1e-10)
    age_columns = _features(train["age"], 0)[:, :2]
    age_only.fit(age_columns, train["failed"] / train["gpu_years"], sample_weight=train["gpu_years"])
    age_expected = age_only.predict(_features(test["age"], 0)[:, :2]) * test["gpu_years"]

    constant_expected = train["failed"].sum() / train["gpu_years"].sum() * test["gpu_years"]

    return pd.DataFrame(
        {
            "model": ["one rate for all GPUs", "age only", "age and cabinet level"],
            "expected_failures": [constant_expected.sum(), age_expected.sum(), full_expected.sum()],
            "real_failures": int(test["failed"].sum()),
            "deviance": [_deviance(test["failed"], e) for e in (constant_expected, age_expected, full_expected)],
        }
    ).round(1)


def main() -> None:
    from src.titan import load_titan

    gpus = load_titan()
    print("Test on GPUs that the model did not see (lower deviance is better):")
    print(evaluate(gpus).to_string(index=False))

    model = fit(failure_table(gpus))  # the final model uses all GPUs
    MODEL_PATH.write_text(json.dumps(model, indent=2) + "\n")
    print(f"\nModel written to {MODEL_PATH}")
    ages, levels = np.array([1, 2, 3, 4]), np.array([0, 1, 2])
    rates = pd.DataFrame({f"level {lv}": failure_rate(ages, lv, model) for lv in levels}, index=[f"age {a}" for a in ages])
    print("Failures for each GPU-year:")
    print((rates * 100).round(1).astype(str).add(" %").to_string())


if __name__ == "__main__":
    main()
