"""The wear model: how many extra GPU failures does a job cause at a site?

REAL DATA: the failure rate of a GPU board for each half year of age and each cabinet level,
counted from 100,889 GPU-years of the Titan supercomputer (see src/titan.py and docs/research/L2.md).
The old Titan boards had a part that corroded. So these rates are an example of a bad case.
They are not a rule for all GPUs.

ASSUMPTIONS (invented by us, marked below): how the load and the weather of a data center map
to a Titan cabinet level, the power of one GPU, and the price of one GPU.

Make the table again with:  python -m src.wear
"""

import functools

import numpy as np
import pandas as pd

from src.contracts import CONFIG_DIR

TABLE_PATH = CONFIG_DIR / "wear_table.csv"
AGE_STEP = 0.5        # years: the width of one age group in the table
MAX_AGE = 6.0         # years: for older boards, few are left in the warm places and the rates jump
LEVELS = [0, 1, 2]    # the cabinet levels of Titan: 0 is next to the cool air, 2 is the warmest
HOURS_PER_YEAR = 8760

# --- Assumptions -----------------------------------------------------------------------------
GPU_KW = 1.0               # assumption: IT power for one GPU, with its share of the server
GPU_PRICE_EUR = 25_000     # assumption: price of one modern data center GPU
GPU_EMBODIED_KG = 164      # NVIDIA product carbon footprint: 1,312 kg CO2e for an HGX H100 board with 8 GPUs
BASE_UTILISATION = 0.5     # assumption: share of the site capacity that other customers use
FREE_COOLING_C = 18.0      # assumption: below this outside temperature, the weather adds no heat stress
HOT_C = 35.0               # assumption: at this outside temperature, the heat stress is at its maximum

TABLE_HEADER = """\
# Failures of GPU boards in the Titan supercomputer, for each age group and cabinet level.
# REAL DATA, counted by `python -m src.wear` from https://github.com/olcf/TitanGPULife
# age = middle of the age group, in years since the board was first put into the machine.
# cage = level in the cabinet: 0 is next to the cool air, 2 is the warmest.
# The failure rate of a group is failed / gpu_years.
"""


# --- Count the failure rate in the Titan data -------------------------------------------------
def failure_table(gpus: pd.DataFrame) -> pd.DataFrame:
    """Count GPU-years and failures for each age group and cabinet level.

    The data counts each board from the age `age_start` to the age `age_end`. A board that is
    counted from age 1.3 to age 2.2 gives 0.2 GPU-years to the group 1-1.5, 0.5 GPU-years to the
    group 1.5-2 and 0.2 GPU-years to the group 2-2.5. If it failed, the failure is in that last group.
    """
    start, end = gpus["age_start"].to_numpy(float), gpus["age_end"].to_numpy(float)
    dead = gpus["dead"].to_numpy(bool)
    parts = []
    for low in np.arange(0, MAX_AGE, AGE_STEP):
        high = low + AGE_STEP
        part = pd.DataFrame(
            {
                "cage": gpus["cage"].to_numpy(),
                "gpu_years": np.clip(np.minimum(end, high) - np.maximum(start, low), 0, None),
                "failed": dead & (end >= low) & (end < high),
            }
        ).groupby("cage", as_index=False).sum()
        part.insert(0, "age", low + AGE_STEP / 2)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    return table[table["gpu_years"] > 0].reset_index(drop=True)


def make_model(table: pd.DataFrame) -> dict:
    """Return the wear model: for each age group, the failure rate at the three cabinet levels.

    The model is only the table of `failure_table()`. Nothing is fitted.
    """
    counts = table.pivot(index="age", columns="cage", values=["failed", "gpu_years"])
    rate = (counts["failed"] / counts["gpu_years"]).reindex(columns=LEVELS)
    if rate.isna().any().any():
        raise ValueError("An age group has no GPU-years for one of the cabinet levels.")
    return {"age": rate.index.to_numpy(float), "rate": rate.to_numpy(float)}


def failure_rate(age_years, heat_level, model: dict | None = None) -> np.ndarray:
    """Return the expected failures for each GPU-year, for an age and a heat level (0 = cool, 2 = hot).

    We read the rate from the table. Between two table values we draw a straight line.
    An age below the first group or above the last group gets the rate of that group.
    """
    model = model or load_model()
    age, level = np.broadcast_arrays(np.asarray(age_years, dtype=float), np.clip(np.asarray(heat_level, dtype=float), 0, 2))
    cool, middle, hot = (np.interp(age, model["age"], model["rate"][:, column]) for column in range(3))
    return np.where(level <= 1, cool + level * (middle - cool), middle + (level - 1) * (hot - middle))


@functools.cache
def load_model() -> dict:
    """Read the table from config/wear_table.csv (in Git, so no download is needed).

    The result is kept in memory, so the file is read only one time.
    """
    return make_model(pd.read_csv(TABLE_PATH, comment="#"))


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

    def extra_failures(temp):
        rate_before = failure_rate(age, heat_level(base_load / capacity, temp), model)
        rate_after = failure_rate(age, heat_level((base_load + load_kw) / capacity, temp), model)
        gpus_before = base_load / GPU_KW
        gpus_after = (base_load + load_kw) / GPU_KW
        return (gpus_after * rate_after - gpus_before * rate_before) / HOURS_PER_YEAR

    # Hot weather can add wear, but it can never remove wear. Without this rule, a hot hour would have
    # the same heat level with and without the job, and the job would look better in hot weather.
    no_weather = np.full(np.shape(temp_c), np.nan)
    extra = np.maximum(extra_failures(temp_c), extra_failures(no_weather))
    return extra * GPU_PRICE_EUR, extra * GPU_EMBODIED_KG


def wear(zone: str, ts: pd.Timestamp, load_kw: float, sites: pd.DataFrame | None = None, temp_c: float = np.nan):
    """The function from the plan: wear of one hour of a job at one site, as (EUR, kg CO2e)."""
    from src.contracts import load_sites

    sites = load_sites() if sites is None else sites
    site = sites[sites["zone"] == zone].iloc[0]
    eur, kg = wear_per_hour(site, [ts], [temp_c], load_kw)
    return float(eur[0]), float(kg[0])


# --- Check the table on GPUs that it did not see ----------------------------------------------
def _deviance(failed, expected) -> float:
    """Poisson deviance: how far the expected counts are from the real counts. Lower is better."""
    failed = np.asarray(failed, dtype=float)
    expected = np.maximum(np.asarray(expected, dtype=float), 0.01)  # a group that expects no failure at all gets a very small number
    log_term = np.zeros_like(failed)
    np.log(failed / expected, out=log_term, where=failed > 0)
    return float(2 * np.sum(failed * log_term - (failed - expected)))


def evaluate(gpus: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Count the rates on 80 % of the GPUs, test on the other 20 %. Compare three tables."""
    in_train = np.random.default_rng(seed).random(len(gpus)) < 0.8
    train, test = failure_table(gpus[in_train]), failure_table(gpus[~in_train])

    def expected(groups: list[str]) -> np.ndarray:
        """Failures that the test GPUs get, if each group has the failure rate of the training GPUs."""
        if not groups:
            return (train["failed"].sum() / train["gpu_years"].sum() * test["gpu_years"]).to_numpy()
        counts = train.groupby(groups)[["failed", "gpu_years"]].sum()
        rate = (counts["failed"] / counts["gpu_years"]).rename("rate")
        return (test.join(rate, on=groups)["rate"].fillna(0) * test["gpu_years"]).to_numpy()

    tables = {"one rate for all GPUs": [], "age only": ["age"], "age and cabinet level": ["age", "cage"]}
    return pd.DataFrame(
        {
            "table": list(tables),
            "expected_failures": [expected(groups).sum() for groups in tables.values()],
            "real_failures": int(test["failed"].sum()),
            "deviance": [_deviance(test["failed"], expected(groups)) for groups in tables.values()],
        }
    ).round(1)


def main() -> None:
    from src.titan import load_titan

    gpus = load_titan()
    print("Test on GPUs that the table did not see (lower deviance is better):")
    print(evaluate(gpus).to_string(index=False))

    table = failure_table(gpus)  # the final table uses all GPUs
    TABLE_PATH.write_text(TABLE_HEADER + table.round({"gpu_years": 1}).astype({"failed": int}).to_csv(index=False))
    print(f"\nTable written to {TABLE_PATH}")
    ages, model = np.array([1, 2, 3, 4, 5]), make_model(table)
    rates = pd.DataFrame({f"level {lv}": failure_rate(ages, lv, model) for lv in LEVELS}, index=[f"age {a}" for a in ages])
    print("Failures for each GPU-year:")
    print((rates * 100).round(2).astype(str).add(" %").to_string())


if __name__ == "__main__":
    main()
