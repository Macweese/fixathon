"""The wear cost of the router: Weibull + Arrhenius for each card (docs/DESIGN.md, "Cost model").

The idea in three steps:
1. Heat speeds up aging. `aging_factor` turns a GPU temperature into "aged hours for each hour".
2. An older card fails more often. `added_hazard` gives the extra expected failures of one card for a run.
3. A failure costs money. `wear_eur` turns the extra expected failures into EUR.

REAL: the SHAPE of the hazard curve (WEIBULL_BETA). It is fitted to the failure counts of the Titan
supercomputer (config/wear_table.csv). The Titan boards had a part that corroded, so they are a bad
case and not a rule for all GPUs (docs/research/L2.md).
REAL, with one ASSUMPTION: the SCALE of the curve (WEIBULL_ETA_FLH). It is the Titan fit too. The
assumption is that a Titan board ran at full load all the time (see below).
ASSUMPTION: the activation energy, the reference temperature and the flat costs in `Params`.

Show the fit and a small table of wear costs with:  python -m src.wear_cost
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.contracts import BOLTZMANN_EV_K, DEFAULT_PARAMS, KG_TO_T, Params
from src.wear import TABLE_PATH

KELVIN_OFFSET = 273.15   # deg C + 273.15 = kelvin
HOURS_PER_YEAR = 8760

# --- A second, harsher scale (ASSUMPTION), only for the check "what if wear is much larger?" ---------
# DESIGN.md: the Llama 3 training run implies about 1e-5 interruptions for each GPU-hour, and many
# of them are transient. "If even 10 % were card losses", that is 1e-6 card losses for each GPU-hour.
# `eta_from_reference` gives the scale for which the hazard has this value at the reference age.
# With the Titan shape, this scale gives old cards (above 22,000 full-load hours) more than 1e-5
# failures for each hour. DESIGN.md names 1e-5 as the upper limit. So it is not the default.
REFERENCE_HAZARD_PER_H = 1e-6   # ASSUMPTION: card losses for each GPU-hour at the reference age
REFERENCE_AGE_FLH = 10_000      # ASSUMPTION: the reference age, in full-load hours

# --- REAL: the shape of the hazard curve --------------------------------------------------------
# REAL: fitted to the Titan failure counts by `fit_weibull` (run `python -m src.wear_cost` to see it).
# The Titan boards were a bad case (a part that corroded, see docs/research/L2.md), and the fit is
# rough: the real failures start suddenly after 3 years, but a Weibull curve rises smoothly.
# A test fits the shape again from the CSV file and compares it with this number.
WEIBULL_BETA = 3.918

# --- The scale of the hazard curve ----------------------------------------------------------------
# REAL: the same fit gives the scale in years of Titan age. A test fits it again from the CSV file.
TITAN_ETA_YEARS = 7.91
# ASSUMPTION: a Titan board ran at full load all the time, so one year of age is 8,760 full-load hours.
# If the boards were idle part of the time, the real scale in full-load hours is SMALLER and wear is LARGER.
TITAN_LOAD_SHARE = 1.0


def weibull_hazard(age, eta, beta):
    """Weibull hazard h(a) = (beta / eta) x (a / eta)^(beta - 1): expected failures for each unit of age.

    `age` and `eta` have the same unit (years, or full-load hours). The result is for each of that unit.
    """
    age = np.asarray(age, dtype=float)
    return (beta / eta) * (age / eta) ** (beta - 1)


def eta_from_reference(beta, hazard_per_h=REFERENCE_HAZARD_PER_H, age_flh=REFERENCE_AGE_FLH):
    """Return the scale eta (full-load hours) for which the hazard at `age_flh` is `hazard_per_h`.

    Solve (beta / eta) x (age / eta)^(beta - 1) = hazard for eta:
        eta = (beta x age^(beta - 1) / hazard)^(1 / beta)
    """
    return (beta * age_flh ** (beta - 1) / hazard_per_h) ** (1 / beta)


WEIBULL_ETA_FLH = TITAN_ETA_YEARS * HOURS_PER_YEAR * TITAN_LOAD_SHARE  # about 69,300 full-load hours
HARSH_ETA_FLH = eta_from_reference(WEIBULL_BETA)  # about 45,900 full-load hours: 5 times the hazard of the Titan fit


# --- Step 1: heat speeds up aging ---------------------------------------------------------------
def aging_factor(theta_gpu_c, params: Params = DEFAULT_PARAMS):
    """Arrhenius factor AF: how many hours a card ages in one hour at the GPU temperature `theta_gpu_c`.

    AF = exp(E_a / k_B x (1 / theta_ref - 1 / theta)). The input is in deg C. The formula needs KELVIN,
    so we convert here. AF is 1 at the reference temperature and larger than 1 above it.
    """
    theta_k = np.asarray(theta_gpu_c, dtype=float) + KELVIN_OFFSET
    theta_ref_k = params.theta_ref_c + KELVIN_OFFSET
    return np.exp(params.activation_energy_ev / BOLTZMANN_EV_K * (1 / theta_ref_k - 1 / theta_k))


# --- Step 2: an older card fails more often -----------------------------------------------------
def added_hazard(age_flh, aged_hours, eta_flh=WEIBULL_ETA_FLH, beta=WEIBULL_BETA):
    """Extra expected failures dH of one card when a run ages it by `aged_hours`.

    dH = ((a + aged_hours) / eta)^beta - (a / eta)^beta
    `age_flh` is the age a of the card before the run, in full-load hours.
    `aged_hours` is the sum over the slots of the run of AF x hours (see `aging_factor`).
    With beta > 1, the same hours add more hazard on an older card.
    """
    age = np.asarray(age_flh, dtype=float)
    return ((age + aged_hours) / eta_flh) ** beta - (age / eta_flh) ** beta


# --- Step 3: a failure costs money --------------------------------------------------------------
def wear_eur(added_hazard, value_eur, embodied_kg, params: Params = DEFAULT_PARAMS):
    """Wear cost of ONE card for one run, in EUR. The wear of a job is the sum over its cards.

    wear = dH x (V + C_restart + rho x lambda x EC / 1000)
    V = value of the card (EUR). C_restart = work that is lost when a card fails (EUR).
    rho x lambda x EC = carbon price of making a new card, if a failed card is replaced.
    EC is in kg and lambda is in EUR for each TONNE. That is why there is a division by 1000.
    The cost of one start (C_cycle) is NOT in here. DESIGN.md counts it one time for each start of a
    JOB, not of a card. The cost engine adds it (src/cost.py).
    """
    if not isinstance(params, Params):
        raise TypeError("wear_eur gives the wear of ONE card. It has no k_gpus argument: add up the cards of a job.")
    embodied_t = np.asarray(embodied_kg, dtype=float) * KG_TO_T
    loss_eur = value_eur + params.restart_eur + params.replace_failed * params.carbon_price_eur_t * embodied_t
    return added_hazard * loss_eur


# --- The Weibull values of a Params object ------------------------------------------------------
def weibull_beta(params: Params = DEFAULT_PARAMS) -> float:
    """The shape to use: `params.weibull_beta` if it is set, else the fitted constant WEIBULL_BETA."""
    return WEIBULL_BETA if params.weibull_beta is None else params.weibull_beta


def weibull_eta_flh(params: Params = DEFAULT_PARAMS) -> float:
    """The scale to use: `params.weibull_eta_flh` if it is set, else the constant WEIBULL_ETA_FLH."""
    return WEIBULL_ETA_FLH if params.weibull_eta_flh is None else params.weibull_eta_flh


def card_wear_eur(age_flh, aged_hours, value_eur, embodied_kg, params: Params = DEFAULT_PARAMS):
    """Steps 2 and 3 in one call: wear of ONE card in EUR, with the beta and eta of `params`."""
    extra_failures = added_hazard(age_flh, aged_hours, eta_flh=weibull_eta_flh(params), beta=weibull_beta(params))
    return wear_eur(extra_failures, value_eur, embodied_kg, params)


# --- Fit the shape to the Titan data ------------------------------------------------------------
def _by_age(table: pd.DataFrame) -> pd.DataFrame:
    """Add up the cabinet levels: one row for each age group, with its GPU-years and failures."""
    return table.groupby("age", as_index=False)[["gpu_years", "failed"]].sum()


def _best_eta(age, gpu_years, failed, beta):
    """The best scale eta for a given shape beta.

    For a fixed beta, the likelihood is highest when the expected failures add up to the real failures.
    That gives a formula for eta, so the fit only has to search for beta.
    """
    return (np.sum(gpu_years * beta * age ** (beta - 1)) / np.sum(failed)) ** (1 / beta)


def fit_weibull(table: pd.DataFrame) -> tuple[float, float]:
    """Fit the Weibull hazard to a failure table. Return (beta, eta in years).

    `table` has the columns age (years, middle of the age group), gpu_years and failed.
    Model: the failures of a group are Poisson with the mean  gpu_years x hazard(age of the group).
    We choose beta and eta so that the real failure counts are as likely as possible (maximum likelihood).
    The shape beta does not depend on the unit of age. Only eta does.
    """
    groups = _by_age(table)
    age, gpu_years, failed = (groups[column].to_numpy(float) for column in ("age", "gpu_years", "failed"))

    def negative_log_likelihood(beta):
        expected = gpu_years * weibull_hazard(age, _best_eta(age, gpu_years, failed, beta), beta)
        return np.sum(expected) - np.sum(failed * np.log(expected))

    best = minimize_scalar(negative_log_likelihood, bounds=(0.05, 50), method="bounded", options={"xatol": 1e-10})
    beta = float(best.x)
    return beta, float(_best_eta(age, gpu_years, failed, beta))


def fit_table(table: pd.DataFrame, beta: float, eta_years: float) -> pd.DataFrame:
    """Real and expected failures for each age group, so that a reader sees how good the fit is."""
    groups = _by_age(table)
    groups["expected"] = groups["gpu_years"] * weibull_hazard(groups["age"], eta_years, beta)
    return groups.rename(columns={"failed": "observed"})


# --- Show the model -----------------------------------------------------------------------------
# Example values for the printed table only. They are not used by the router.
EXAMPLE_VALUE_EUR = 25_000      # ASSUMPTION: value of an H100-like card
EXAMPLE_EMBODIED_KG = 164       # NVIDIA: 1,312 kg CO2e for an HGX H100 board with 8 GPUs, so 164 kg for each card
EXAMPLE_AGES_FLH = {"new card (2,000 h)": 2_000, "old card (30,000 h)": 30_000}  # ASSUMPTION: example ages
EXAMPLE_TEMPS_C = [63.0, 67.0, 72.0]  # the range of `gpu_temp_c` in src/contracts.py


def main() -> None:
    table = pd.read_csv(TABLE_PATH, comment="#")
    beta, eta_years = fit_weibull(table)
    print("Weibull fit to the Titan failure table (REAL data, a bad case, see docs/research/L2.md)")
    print(f"  beta (shape) = {beta:.4f}    eta (scale) = {eta_years:.2f} years of Titan age")
    if beta <= 1:
        print("  WARNING: beta <= 1. The model needs beta > 1. Do not change it by hand: tell the team.")
    if abs(beta - WEIBULL_BETA) > 0.001 or abs(eta_years - TITAN_ETA_YEARS) > 0.01:
        print(f"  WARNING: the constants WEIBULL_BETA = {WEIBULL_BETA} and TITAN_ETA_YEARS = {TITAN_ETA_YEARS} are not the fitted values. Update them.")
    print("\nHow good is the fit? Real and expected failures for each age group:")
    print(fit_table(table, beta, eta_years).round({"gpu_years": 0, "expected": 1}).to_string(index=False))
    print("The fit is rough: the real failures start suddenly after 3 years, a Weibull curve rises smoothly.")

    print(f"\nScale: eta = {WEIBULL_ETA_FLH:,.0f} full-load hours (the Titan fit; ASSUMPTION: Titan ran at full load all the time).")
    print(f"The harsher scale for the check: eta = {HARSH_ETA_FLH:,.0f} full-load hours ({REFERENCE_HAZARD_PER_H:g} for each hour at {REFERENCE_AGE_FLH:,} h).")
    for age in (5_000, 10_000, 30_000, 40_000):
        hazard, harsh = (weibull_hazard(age, eta, WEIBULL_BETA) for eta in (WEIBULL_ETA_FLH, HARSH_ETA_FLH))
        print(f"  hazard at {age:>6,} h: {hazard:.2e} for each hour = {hazard * HOURS_PER_YEAR:6.2%} for each year at full load"
              f"   (harsher scale: {harsh:.2e})")
    print(f"\nWear in EUR for one hour of full load, card value {EXAMPLE_VALUE_EUR:,} EUR (ASSUMPTION).")
    no_start_cost = DEFAULT_PARAMS
    factor = aging_factor(EXAMPLE_TEMPS_C)  # aged hours for one hour at each temperature
    rows = {name: card_wear_eur(age, factor, EXAMPLE_VALUE_EUR, EXAMPLE_EMBODIED_KG, no_start_cost)
            for name, age in EXAMPLE_AGES_FLH.items()}
    result = pd.DataFrame(rows, index=[f"{temp:.0f} C" for temp in EXAMPLE_TEMPS_C]).T
    result.loc["aging factor AF"] = factor
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
