import numpy as np
import pandas as pd
import pytest

from src.contracts import ZONES, Weights, load_sites
from src.forecast import backtest
from src.mock import make_mock_grid
from src.replay import (
    HOME_ZONE,
    OURS,
    REFERENCE,
    STRATEGIES,
    complete_days,
    free_capacity,
    make_jobs,
    replay,
    site_share,
    summary,
)


@pytest.fixture(scope="module")
def mock_run():
    grid = make_mock_grid(days=30)
    forecast = backtest(grid, days=6)
    sites = load_sites()
    days = complete_days(forecast)
    jobs = make_jobs(forecast, days, seed=1)
    return grid, forecast, sites, jobs, replay(grid, forecast, sites, jobs)


def test_jobs_fit_in_their_day(mock_run):
    _, forecast, _, jobs, _ = mock_run
    day_end = forecast.groupby("made_at")["ts"].max() + pd.Timedelta(hours=1)
    assert (jobs["deadline"] <= jobs["made_at"].map(day_end)).all()
    assert (jobs["deadline"] - jobs["earliest_start"] >= pd.to_timedelta(jobs["duration_h"], unit="h")).all()
    # The same seed gives the same jobs.
    pd.testing.assert_frame_equal(jobs, make_jobs(forecast, complete_days(forecast), seed=1))


def test_every_job_has_one_row_for_each_strategy(mock_run):
    *_, jobs, placements = mock_run
    assert len(placements) == len(jobs) * len(STRATEGIES)
    assert placements["is_mock"].all()


def test_no_site_is_ever_above_its_capacity(mock_run):
    _, _, sites, _, placements = mock_run
    capacity = free_capacity(sites)
    placed = placements[placements["strategy"] != REFERENCE].dropna(subset=["zone"])  # the reference has no limit
    assert placed["strategy"].nunique() == len(STRATEGIES) - 1
    for (_, zone), part in placed.groupby(["strategy", "zone"]):
        # Add +power at the start of each job and -power at its end. The running sum is the load.
        end = part["start_ts"] + pd.to_timedelta(part["duration_h"], unit="h")
        changes = pd.concat([pd.Series(part["power_kw"].to_numpy(), index=part["start_ts"]),
                             pd.Series(-part["power_kw"].to_numpy(), index=end)]).groupby(level=0).sum().sort_index()
        assert changes.cumsum().max() <= capacity[zone] + 1e-9


def test_jobs_run_inside_their_window(mock_run):
    *_, jobs, placements = mock_run
    merged = placements.dropna(subset=["zone"]).merge(jobs, on="job_id", suffixes=("", "_job"))
    assert (merged["start_ts"] >= merged["earliest_start"]).all()
    assert (merged["start_ts"] + pd.to_timedelta(merged["duration_h"], unit="h") <= merged["deadline"]).all()


def test_reference_runs_every_job_at_the_home_site_at_once(mock_run):
    *_, jobs, placements = mock_run
    reference = placements[placements["strategy"] == REFERENCE].merge(jobs, on="job_id", suffixes=("", "_job"))
    assert len(reference) == len(jobs)
    assert (reference["zone"] == HOME_ZONE).all()
    assert (reference["start_ts"] == reference["earliest_start"]).all()


def test_reference_has_no_capacity_limit():
    """Three jobs of 80 kW at the same hours. The home site has only 100 kW free. The reference takes all three."""
    ts = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    rows = [{"ts": t, "zone": zone, "price_eur_mwh": 10.0, "ci_g_kwh": 100.0, "temp_c": 5.0, "is_mock": True}
            for zone in (HOME_ZONE, "B") for t in ts]
    grid = pd.DataFrame(rows)
    forecast = grid.assign(ci_baseline=100.0, ci_actual=100.0, horizon_h=12, made_at=ts[0] - pd.Timedelta(hours=11))
    sites = pd.DataFrame({"zone": [HOME_ZONE, "B"], "city": ["home", "b"], "lat": [0, 0], "lon": [0, 0],
                          "base_pue": [1.0, 1.0], "fleet_age_years": [3.0, 3.0], "capacity_kw": [200.0, 200.0]})
    jobs = pd.DataFrame({"job_id": [0, 1, 2], "made_at": forecast["made_at"].iloc[0], "power_kw": 80.0, "duration_h": 4,
                         "earliest_start": ts[0], "deadline": ts[-1] + pd.Timedelta(hours=1)})
    strategies = {REFERENCE: (None, "model"), "Lowest price": (Weights(price=1, carbon=0, wear=0), "model")}
    placements = replay(grid, forecast, sites, jobs, strategies)
    reference = placements[placements["strategy"] == REFERENCE]
    assert list(reference["zone"]) == [HOME_ZONE] * 3
    assert (reference["start_ts"] == ts[0]).all() and (reference["wear_eur"] > 0).all()
    # The other strategy has the limit: one job at each site, and no place for the third job.
    other = placements[placements["strategy"] == "Lowest price"]
    assert other["zone"].notna().sum() == 2
    # Only the jobs that every strategy placed are compared.
    assert list(summary(placements)["jobs"]) == [2, 2]


def test_each_strategy_is_good_at_its_own_factor(mock_run):
    table = summary(mock_run[-1])
    main = table.loc[[REFERENCE, "Lowest price", "Lowest carbon", OURS]]
    assert main["cost_eur"].idxmin() == "Lowest price"
    # The carbon strategy plans with a forecast and the best site can be full. So it is not always the
    # very best. But it must be far below the reference, and below the strategy that also looks at wear.
    assert table.at["Lowest carbon", "co2_kg"] < 0.5 * table.at[REFERENCE, "co2_kg"]
    assert table.at["Lowest carbon", "co2_kg"] < table.at[OURS, "co2_kg"]
    assert main["wear_eur"].idxmin() == OURS
    assert table.at[REFERENCE, "total_eur_vs_ref_pct"] == 0
    assert table["jobs"].nunique() == 1  # every strategy is compared on the same jobs


def test_site_share_adds_up_to_100(mock_run):
    share = site_share(mock_run[-1])
    assert np.allclose(share.sum(axis=1), 100)
    assert set(share.columns) <= set(ZONES)


def test_full_site_sends_the_job_to_the_next_best_place():
    """Two jobs want the same cheap hour at a small site. The second job must go to a different place."""
    ts = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    rows = [{"ts": t, "zone": zone, "price_eur_mwh": price, "ci_g_kwh": 100.0, "temp_c": 5.0, "is_mock": True}
            for zone, price in [("A", 10.0), ("B", 50.0)] for t in ts]
    grid = pd.DataFrame(rows)
    forecast = grid.assign(ci_baseline=100.0, ci_actual=100.0, horizon_h=12, made_at=ts[0] - pd.Timedelta(hours=11))
    sites = pd.DataFrame({"zone": ["A", "B"], "city": ["a", "b"], "lat": [0, 0], "lon": [0, 0],
                          "base_pue": [1.0, 1.0], "fleet_age_years": [1.0, 1.0], "capacity_kw": [200.0, 200.0]})
    jobs = pd.DataFrame({"job_id": [0, 1], "made_at": forecast["made_at"].iloc[0], "power_kw": 80.0, "duration_h": 4,
                         "earliest_start": ts[0], "deadline": ts[-1] + pd.Timedelta(hours=1)})
    cheapest = {"Lowest price": (Weights(price=1, carbon=0, wear=0), "model")}
    placements = replay(grid, forecast, sites, jobs, cheapest)
    # Site A has 100 kW free (half of 200). One job of 80 kW fits. The second job goes to site B.
    assert list(placements["zone"]) == ["A", "B"]


def test_wear_of_all_jobs_adds_up_to_the_wear_of_the_final_load(mock_run):
    """Each job is charged the extra wear on top of the load before it. So the sum over all jobs
    of a site must be the same as: wear with the final load minus wear with the load at the start.

    This is exact when the weather is cool, as in the mock data (below 18 degrees C).
    """
    from src.wear import BASE_UTILISATION, GPU_KW, GPU_PRICE_EUR, HOURS_PER_YEAR, failure_rate, heat_level

    grid, _, sites, _, placements = mock_run
    placed = placements.dropna(subset=["zone"])
    for (_, zone), part in placed.groupby(["strategy", "zone"]):
        site = sites[sites["zone"] == zone].iloc[0]
        base = BASE_UTILISATION * site["capacity_kw"]
        hours = pd.date_range(part["start_ts"].min(), periods=24 * 40, freq="h")
        load = pd.Series(base, index=hours)
        for job in part.itertuples():
            load[job.start_ts:job.start_ts + pd.Timedelta(hours=job.duration_h - 1)] += job.power_kw
        temp = grid[grid["zone"] == zone].set_index("ts")["temp_c"].reindex(hours).to_numpy()

        def failures_per_hour(load_kw, site=site, temp=temp):
            rate = failure_rate(site["fleet_age_years"], heat_level(load_kw / site["capacity_kw"], temp))
            return load_kw / GPU_KW * rate / HOURS_PER_YEAR

        expected = ((failures_per_hour(load.to_numpy()) - failures_per_hour(base)) * GPU_PRICE_EUR).sum()
        assert part["wear_eur"].sum() == pytest.approx(expected, rel=1e-9)


def test_second_job_at_the_same_site_and_hours_causes_more_wear():
    """A site that is already busy gets hotter with one more job. The second job must cost more wear."""
    ts = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    grid = pd.DataFrame({"ts": ts, "zone": "A", "price_eur_mwh": 10.0, "ci_g_kwh": 100.0, "temp_c": 5.0, "is_mock": True})
    forecast = grid.assign(ci_baseline=100.0, ci_actual=100.0, horizon_h=12, made_at=ts[0] - pd.Timedelta(hours=11))
    sites = pd.DataFrame({"zone": ["A"], "city": ["a"], "lat": [0], "lon": [0], "base_pue": [1.0],
                          "fleet_age_years": [3.0], "capacity_kw": [400.0]})
    jobs = pd.DataFrame({"job_id": [0, 1], "made_at": forecast["made_at"].iloc[0], "power_kw": 80.0, "duration_h": 4,
                         "earliest_start": ts[0], "deadline": ts[-1] + pd.Timedelta(hours=1)})
    placements = replay(grid, forecast, sites, jobs, {"Lowest price": (Weights(price=1, carbon=0, wear=0), "model")})
    first, second = placements["wear_eur"]
    assert second > first > 0
    assert placements["cost_eur"].nunique() == 1  # the electricity cost of the two jobs is the same


def test_a_day_with_a_missing_hour_is_not_complete(mock_run):
    _, forecast, *_ = mock_run
    days = complete_days(forecast)
    one_hour = (forecast["made_at"] == days[1]) & (forecast["zone"] == "PL")
    without_one_hour = forecast.drop(index=forecast.index[one_hour][5])
    assert complete_days(without_one_hour) == [day for day in days if day != days[1]]
    # A value that is missing is the same as an hour that is missing.
    no_real_value = forecast.copy()
    no_real_value.loc[forecast.index[one_hour][5], "ci_actual"] = np.nan
    assert complete_days(no_real_value) == complete_days(without_one_hour)


def test_a_forecast_table_without_the_replay_columns_gives_a_clear_error(mock_run):
    _, forecast, *_ = mock_run
    with pytest.raises(ValueError, match="src.forecast"):
        complete_days(forecast.drop(columns=["made_at", "ci_baseline", "ci_actual"]))
