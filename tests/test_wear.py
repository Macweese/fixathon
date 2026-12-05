import numpy as np
import pandas as pd
import pytest

from src.contracts import Job, Weights, load_sites
from src.rank import rank
from src.wear import (
    MAX_AGE,
    failure_rate,
    failure_table,
    heat_level,
    load_model,
    make_model,
    wear,
    wear_per_hour,
)


def test_failure_table_by_hand():
    # Board 1 is counted from age 0 to age 0.7, and it fails. Board 2 is counted from age 1.3 to age 2.2.
    gpus = pd.DataFrame({"age_start": [0.0, 1.3], "age_end": [0.7, 2.2], "dead": [True, False], "cage": [1, 1]})
    table = failure_table(gpus).set_index("age")
    # Age group 0-0.5: board 1 gives 0.5 years. No failure.
    assert table.at[0.25, "gpu_years"] == pytest.approx(0.5)
    assert table.at[0.25, "failed"] == 0
    # Age group 0.5-1: board 1 gives 0.2 years and fails there.
    assert table.at[0.75, "gpu_years"] == pytest.approx(0.2)
    assert table.at[0.75, "failed"] == 1
    # Board 2 gives nothing before age 1.3: the data did not see it at that age.
    assert table.at[1.25, "gpu_years"] == pytest.approx(0.2)
    assert table.at[1.75, "gpu_years"] == pytest.approx(0.5)
    assert table.at[2.25, "gpu_years"] == pytest.approx(0.2)
    assert table["gpu_years"].sum() == pytest.approx(0.7 + 0.9)
    assert table["failed"].sum() == 1


def _small_table():
    """Two age groups and three cabinet levels, with easy rates: 1, 2, 4 % at age 1 and 3, 6, 12 % at age 2."""
    return pd.DataFrame({"age": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0], "cage": [0, 1, 2, 0, 1, 2],
                         "gpu_years": 1000.0, "failed": [10, 20, 40, 30, 60, 120]})


def test_the_model_is_the_table_with_straight_lines_between_its_values():
    model = make_model(_small_table())
    assert failure_rate(1.0, 0, model) == pytest.approx(0.01)
    assert failure_rate(2.0, 2, model) == pytest.approx(0.12)
    assert failure_rate(1.5, 1, model) == pytest.approx(0.04)    # half way between age 1 and age 2
    assert failure_rate(1.0, 1.5, model) == pytest.approx(0.03)  # half way between level 1 and level 2
    assert failure_rate(0.2, 1, model) == pytest.approx(0.02)    # younger than the table: the first age group
    assert failure_rate(9.0, 1, model) == pytest.approx(0.06)    # older than the table: the last age group
    assert failure_rate(1.0, 5, model) == pytest.approx(0.04)    # there is no level above 2


def test_a_table_without_one_cabinet_level_is_an_error():
    with pytest.raises(ValueError, match="cabinet level"):
        make_model(_small_table().query("cage != 2"))


def test_the_real_table_rises_with_heat_and_with_age_after_two_years():
    model = load_model()
    assert failure_rate(3, 0, model) < failure_rate(3, 1, model) < failure_rate(3, 2, model)
    assert failure_rate(2, 1, model) < failure_rate(3, 1, model) < failure_rate(4, 1, model)
    # Young boards fail rarely, at every cabinet level: less than 0.5 % for each year.
    young = failure_rate(np.array([0.5, 1.0, 1.5, 2.0]), np.array([[0], [1], [2]]), model)
    assert young.shape == (3, 4) and (young < 0.005).all()
    # We do not go beyond the oldest age group of the table.
    assert failure_rate(9, 1, model) == pytest.approx(failure_rate(MAX_AGE, 1, model))


def test_heat_level_stays_between_0_and_2():
    assert heat_level(0.0, 5.0) == pytest.approx(0.0)
    assert heat_level(0.5, 5.0) == pytest.approx(1.0)
    assert heat_level(3.0, 5.0) == pytest.approx(2.0)   # more than full load
    assert heat_level(0.0, 50.0) == pytest.approx(2.0)  # very hot weather
    assert heat_level(0.5, np.nan) == pytest.approx(1.0)  # no temperature: the weather adds nothing


def test_wear_is_higher_for_an_old_site_and_for_a_larger_job():
    hours = pd.date_range("2026-12-01", periods=3, freq="h", tz="UTC")
    temp = np.full(3, 5.0)
    young = pd.Series({"capacity_kw": 500.0, "fleet_age_years": 1.0})
    old = pd.Series({"capacity_kw": 500.0, "fleet_age_years": 4.0})
    young_eur, young_kg = wear_per_hour(young, hours, temp, 50.0)
    old_eur, _ = wear_per_hour(old, hours, temp, 50.0)
    big_eur, _ = wear_per_hour(old, hours, temp, 100.0)
    assert len(young_eur) == 3 and (young_eur > 0).all() and (young_kg > 0).all()
    assert (old_eur > young_eur).all()
    assert (big_eur > old_eur).all()


def test_wear_is_higher_at_a_busy_site():
    hours = pd.date_range("2026-12-01", periods=1, freq="h", tz="UTC")
    quiet = pd.Series({"capacity_kw": 500.0, "fleet_age_years": 3.0, "base_load_kw": 100.0})
    busy = pd.Series({"capacity_kw": 500.0, "fleet_age_years": 3.0, "base_load_kw": 400.0})
    assert wear_per_hour(busy, hours, [5.0], 50.0)[0][0] > wear_per_hour(quiet, hours, [5.0], 50.0)[0][0]


def test_hot_weather_never_lowers_the_wear():
    """In very hot weather the site is at the top heat level with and without the job.

    A simple difference would then say that the job adds almost no wear. That is wrong.
    """
    site = pd.Series({"zone": "X", "capacity_kw": 400.0, "fleet_age_years": 4.0})
    temps = np.array([np.nan, 5.0, 18.0, 22.0, 26.0, 30.0, 35.0, 45.0])
    eur, kg = wear_per_hour(site, None, temps, 50.0, base_load_kw=200.0)
    no_weather = eur[0]
    assert no_weather > 0
    assert eur[1] == pytest.approx(no_weather)        # cool weather adds nothing
    assert (eur >= no_weather - 1e-12).all()          # weather never makes the job cheaper
    assert (np.diff(eur[1:]) >= -1e-12).all()         # hotter is never cheaper
    assert np.allclose(kg / eur, kg[0] / eur[0])      # the CO2 of the wear follows the same rule
    # At a site with a low load, hot weather makes the job cost more wear.
    cool, hot = wear_per_hour(site, None, [5.0, 45.0], 50.0, base_load_kw=40.0)[0]
    assert hot > cool > 0


def test_wear_function_from_the_plan():
    eur, kg = wear("PL", pd.Timestamp("2026-12-01", tz="UTC"), 50.0)
    assert eur > 0 and kg > 0


def test_the_wear_weight_changes_the_ranking():
    # Same price and carbon at both sites. Only the age of the hardware is different.
    ts = pd.date_range("2026-12-01", periods=4, freq="h", tz="UTC")
    frame = pd.concat([pd.DataFrame({"ts": ts, "zone": z, "price_eur_mwh": 100.0, "ci_g_kwh": 100.0}) for z in ("NEW", "OLD")])
    sites = load_sites().iloc[:2].copy()
    sites["zone"], sites["fleet_age_years"], sites["base_pue"], sites["capacity_kw"] = ["NEW", "OLD"], [1.0, 4.0], 1.2, 500.0
    job = Job(50.0, 2, ts[0], ts[-1] + pd.Timedelta(hours=1))
    best = rank(job, Weights(price=0, carbon=0, wear=1), frame, sites).iloc[0]
    assert best["zone"] == "NEW"


def test_wear_is_higher_at_a_site_that_is_already_busy():
    site = pd.Series({"zone": "X", "capacity_kw": 400.0, "fleet_age_years": 3.0})
    quiet, _ = wear_per_hour(site, None, [5.0], 50.0, base_load_kw=100.0)
    busy, _ = wear_per_hour(site, None, [5.0], 50.0, base_load_kw=300.0)
    assert busy[0] > quiet[0] > 0


def test_load_for_each_hour_gives_the_same_wear_as_one_call_for_each_hour():
    site = pd.Series({"zone": "X", "capacity_kw": 400.0, "fleet_age_years": 3.0})
    loads, temps = np.array([100.0, 200.0, 300.0]), np.array([5.0, 20.0, 30.0])
    together, _ = wear_per_hour(site, None, temps, 50.0, base_load_kw=loads)
    one_by_one = [wear_per_hour(site, None, [t], 50.0, base_load_kw=load)[0][0] for load, t in zip(loads, temps, strict=True)]
    assert np.allclose(together, one_by_one)
