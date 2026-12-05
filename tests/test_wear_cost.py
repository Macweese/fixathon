"""Tests for the wear cost (src/wear_cost.py). They need no network: the Titan table is in Git."""

import math

import numpy as np
import pandas as pd
import pytest

from src.contracts import Params
from src.wear import TABLE_PATH
from src.wear_cost import (
    HARSH_ETA_FLH,
    REFERENCE_AGE_FLH,
    REFERENCE_HAZARD_PER_H,
    TITAN_ETA_YEARS,
    WEIBULL_BETA,
    WEIBULL_ETA_FLH,
    added_hazard,
    aging_factor,
    card_wear_eur,
    eta_from_reference,
    fit_table,
    fit_weibull,
    wear_eur,
    weibull_beta,
    weibull_eta_flh,
    weibull_hazard,
)

# Flat costs with round numbers, so that the hand calculations below are easy to follow.
ROUND = Params(carbon_price_eur_t=80.0, restart_eur=5.0, replace_failed=1.0, cycle_eur=0.01)


# --- aging_factor ---------------------------------------------------------------------------------
def test_aging_factor_is_one_at_the_reference_temperature():
    assert aging_factor(70.0) == pytest.approx(1.0)
    assert aging_factor(60.0, Params(theta_ref_c=60.0)) == pytest.approx(1.0)


def test_aging_factor_by_hand_in_kelvin():
    # 70 C = 343.15 K and 80 C = 353.15 K.
    # E_a / k_B = 0.7 eV / 8.617333e-5 eV/K = 8123.16 K
    # 1 / 343.15 - 1 / 353.15 = 8.2520e-5 per K
    # 8123.16 x 8.2520e-5 = 0.67032, and exp(0.67032) = 1.9549
    by_hand = math.exp(0.7 / 8.617333e-5 * (1 / 343.15 - 1 / 353.15))
    assert by_hand == pytest.approx(1.9549, abs=1e-4)
    assert aging_factor(80.0) == pytest.approx(by_hand)
    # With deg C in the formula (the bug), the result would be about two million.


def test_aging_factor_rises_with_temperature():
    factors = aging_factor(np.array([63.0, 67.0, 70.0, 72.0, 80.0]))
    assert factors.shape == (5,)
    assert np.all(np.diff(factors) > 0)
    assert factors[0] < 1 < factors[3]


# --- added_hazard ---------------------------------------------------------------------------------
def test_added_hazard_by_hand():
    # eta = 100 h, beta = 2, age 10 h, run of 10 aged hours: (20 / 100)^2 - (10 / 100)^2 = 0.04 - 0.01
    assert added_hazard(10.0, 10.0, eta_flh=100.0, beta=2.0) == pytest.approx(0.03)


def test_added_hazard_is_zero_for_zero_hours():
    assert np.all(added_hazard(np.array([0.0, 5_000.0, 30_000.0]), 0.0) == 0.0)


def test_added_hazard_rises_with_age_for_the_same_hours():
    assert WEIBULL_BETA > 1
    extra = added_hazard(np.array([0.0, 2_000.0, 10_000.0, 30_000.0]), 8.0)
    assert np.all(extra > 0)
    assert np.all(np.diff(extra) > 0)


def test_added_hazard_two_steps_give_the_same_total_as_one_step():
    age, first, second = 12_000.0, 30.0, 50.0
    two_steps = added_hazard(age, first) + added_hazard(age + first, second)
    assert two_steps == pytest.approx(added_hazard(age, first + second), rel=1e-9)


def test_added_hazard_of_a_short_run_is_hazard_times_hours():
    # For a run that is short next to the age of the card: dH = h(a) x hours.
    extra = added_hazard(REFERENCE_AGE_FLH, 1.0)
    assert extra == pytest.approx(weibull_hazard(REFERENCE_AGE_FLH, WEIBULL_ETA_FLH, WEIBULL_BETA) * 1.0, rel=1e-3)


# --- wear_eur -------------------------------------------------------------------------------------
def test_wear_eur_by_hand_with_every_unit_conversion():
    # dH = 0.001 expected failures. V = 20,000 EUR. C_restart = 5 EUR. EC = 200 kg. lambda = 80 EUR/t.
    # Carbon price of a new card: 1 x 80 EUR/t x 200 kg / 1000 kg/t = 80 x 0.2 t = 16 EUR
    # Loss if the card fails:     20,000 + 5 + 16 = 20,021 EUR
    # Expected loss:              0.001 x 20,021 = 20.021 EUR
    # The cost of one start is not in wear_eur: the cost engine adds it one time for each job.
    assert wear_eur(0.001, 20_000.0, 200.0, ROUND) == pytest.approx(20.021)
    # Without the division by 1000, the carbon part would be 16,000 EUR and the result 36.005 EUR.


def test_wear_eur_without_replacement_has_no_carbon_part():
    no_replacement = Params(carbon_price_eur_t=80.0, restart_eur=5.0, replace_failed=0.0, cycle_eur=0.01)
    assert wear_eur(0.001, 20_000.0, 200.0, no_replacement) == pytest.approx(0.001 * 20_005)


def test_wear_eur_gives_one_value_for_each_card():
    extra = np.array([0.001, 0.002, 0.0])
    value = np.array([20_000.0, 10_000.0, 20_000.0])
    embodied = np.array([200.0, 100.0, 200.0])
    per_card = wear_eur(extra, value, embodied, ROUND)
    # Card 2: 0.002 x (10,000 + 5 + 80 x 100 / 1000) = 0.002 x 10,013 = 20.026
    # Card 3: no added hazard, so no wear
    assert per_card == pytest.approx([20.021, 20.026, 0.0])
    assert per_card.sum() == pytest.approx(40.047)  # the wear of a job with these three cards, before its start cost


def test_wear_eur_has_no_k_gpus_argument():
    with pytest.raises(TypeError):
        wear_eur(0.001, 20_000.0, 200.0, 4)


# --- The scale and the sanity number of DESIGN.md -------------------------------------------------
def test_the_scale_is_the_titan_fit_and_stays_below_the_limit_of_the_design():
    _, eta_years = fit_weibull(pd.read_csv(TABLE_PATH, comment="#"))
    assert eta_years == pytest.approx(TITAN_ETA_YEARS, abs=0.01)
    assert WEIBULL_ETA_FLH == pytest.approx(TITAN_ETA_YEARS * 8760)
    # DESIGN.md: 1e-5 failures for each GPU-hour is the upper limit. The oldest card of the demo fleet is below 40,000 h.
    assert weibull_hazard(40_000, WEIBULL_ETA_FLH, WEIBULL_BETA) < 1.3e-5
    assert weibull_hazard(37_500, WEIBULL_ETA_FLH, WEIBULL_BETA) < 1e-5


def test_the_harsher_scale_gives_the_reference_hazard_at_the_reference_age():
    assert HARSH_ETA_FLH == pytest.approx(eta_from_reference(WEIBULL_BETA))
    assert weibull_hazard(REFERENCE_AGE_FLH, HARSH_ETA_FLH, WEIBULL_BETA) == pytest.approx(REFERENCE_HAZARD_PER_H)
    # Hand check of the formula with easy numbers: beta = 2, hazard 0.02 at age 100 -> eta = sqrt(2 x 100 / 0.02) = 100
    assert eta_from_reference(2.0, hazard_per_h=0.02, age_flh=100.0) == pytest.approx(100.0)
    assert weibull_hazard(100.0, 100.0, 2.0) == pytest.approx(0.02)


def test_sanity_number_of_the_design():
    # DESIGN.md: 1e-6 card losses per GPU-hour x a card of 20,000 to 25,000 EUR = about 0.02 EUR per hour.
    # One hour at the reference temperature (AF = 1) on a card at the reference age. No start cost.
    # This is the harsher scale, not the default one.
    no_start_cost = Params(weibull_eta_flh=HARSH_ETA_FLH)
    aged_hours = aging_factor(no_start_cost.theta_ref_c) * 1.0
    per_hour = card_wear_eur(REFERENCE_AGE_FLH, aged_hours, np.array([20_000.0, 25_000.0]), 164.0, no_start_cost)
    assert per_hour == pytest.approx([0.020, 0.025], rel=0.01)


# --- Params can replace beta and eta --------------------------------------------------------------
def test_params_replace_the_weibull_constants():
    assert weibull_beta() == WEIBULL_BETA
    assert weibull_eta_flh() == WEIBULL_ETA_FLH
    own = Params(weibull_beta=2.0, weibull_eta_flh=100.0, restart_eur=0.0, replace_failed=0.0, cycle_eur=0.0)
    assert weibull_beta(own) == 2.0
    assert weibull_eta_flh(own) == 100.0
    # dH = (20 / 100)^2 - (10 / 100)^2 = 0.03, and 0.03 x 1,000 EUR = 30 EUR
    assert card_wear_eur(10.0, 10.0, 1_000.0, 164.0, own) == pytest.approx(30.0)


def test_card_wear_eur_with_default_params_uses_the_constants():
    expected = wear_eur(added_hazard(5_000.0, 24.0), 25_000.0, 164.0)
    assert card_wear_eur(5_000.0, 24.0, 25_000.0, 164.0) == pytest.approx(expected)


# --- The fit --------------------------------------------------------------------------------------
def exact_table(beta: float, eta: float) -> pd.DataFrame:
    """A small failure table in which the failures are exactly the Weibull expectation."""
    age = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 0.5, 1.5, 2.5, 3.5, 4.5])
    gpu_years = np.array([1000.0, 900.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0])
    hazard = (beta / eta) * (age / eta) ** (beta - 1)
    return pd.DataFrame({"age": age, "cage": [0] * 5 + [1] * 5, "gpu_years": gpu_years, "failed": gpu_years * hazard})


def test_fit_finds_the_weibull_that_made_the_table():
    beta, eta_years = fit_weibull(exact_table(beta=2.5, eta=6.0))
    assert beta == pytest.approx(2.5, abs=1e-4)
    assert eta_years == pytest.approx(6.0, abs=1e-3)


def test_fit_can_find_a_shape_below_one():
    # The fit must report what the data says, also when the hazard falls with age.
    beta, eta_years = fit_weibull(exact_table(beta=0.7, eta=3.0))
    assert beta == pytest.approx(0.7, abs=1e-4)
    assert eta_years == pytest.approx(3.0, abs=1e-3)


def test_the_shape_does_not_depend_on_the_unit_of_age():
    in_years = exact_table(beta=2.5, eta=6.0)
    in_hours = in_years.assign(age=in_years["age"] * 8760, gpu_years=in_years["gpu_years"] * 8760)
    beta, eta_hours = fit_weibull(in_hours)
    assert beta == pytest.approx(2.5, abs=1e-4)
    assert eta_hours == pytest.approx(6.0 * 8760, rel=1e-4)


def test_the_constant_is_the_fit_to_the_titan_table():
    table = pd.read_csv(TABLE_PATH, comment="#")
    beta, eta_years = fit_weibull(table)
    assert beta == pytest.approx(WEIBULL_BETA, abs=0.001)
    assert beta > 1
    # The fitted curve expects as many failures in total as the table has.
    fit = fit_table(table, beta, eta_years)
    assert len(fit) == table["age"].nunique()
    assert fit["observed"].sum() == table["failed"].sum()
    assert fit["expected"].sum() == pytest.approx(table["failed"].sum(), rel=1e-6)
