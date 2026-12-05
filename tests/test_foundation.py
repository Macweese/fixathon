import numpy as np
import pandas as pd
import pytest

from src.baseline import mae, persistence_forecast
from src.contracts import FORECAST_COLUMNS, GRID_COLUMNS, RANK_COLUMNS, ZONES, Job, Weights, load_sites
from src.mock import make_mock_forecast, make_mock_grid
from src.pue import pue
from src.rank import _scale, _window_sums, candidates, has_room, rank, score, wear_v0


def _tiny_frame():
    """Two zones, four hours, easy numbers."""
    ts = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    a = pd.DataFrame({"ts": ts, "zone": "A", "price_eur_mwh": [100, 50, 50, 100], "ci_g_kwh": [10, 10, 10, 10]})
    b = pd.DataFrame({"ts": ts, "zone": "B", "price_eur_mwh": [10, 10, 10, 10], "ci_g_kwh": [500, 500, 500, 500]})
    return pd.concat([a, b], ignore_index=True), ts


def _tiny_sites():
    return pd.DataFrame({"zone": ["A", "B"], "city": ["a", "b"], "lat": [0, 0], "lon": [0, 0],
                         "base_pue": [1.0, 2.0], "fleet_age_years": [1, 1], "capacity_kw": [100, 100]})


def test_mock_data_has_the_agreed_columns():
    grid = make_mock_grid(days=2)
    assert list(grid.columns) == GRID_COLUMNS
    assert set(grid["zone"]) == set(ZONES)
    assert len(grid) == 2 * 24 * len(ZONES)
    assert grid["is_mock"].all()
    assert list(make_mock_forecast(grid).columns) == FORECAST_COLUMNS


def test_site_table_has_all_zones():
    assert set(load_sites()["zone"]) == set(ZONES)


def test_pue_rises_only_above_the_free_cooling_temperature():
    assert pue(1.2, 5.0) == pytest.approx(1.2)
    assert pue(1.2, 28.0) == pytest.approx(1.3)


def test_window_sums():
    assert _window_sums(np.array([1.0, 2.0, 3.0, 4.0]), 2).tolist() == [3.0, 5.0, 7.0]


def test_candidates_cost_and_co2_by_hand():
    frame, ts = _tiny_frame()
    job = Job(power_kw=10, duration_h=2, earliest_start=ts[0], deadline=ts[-1] + pd.Timedelta(hours=1))
    table = candidates(frame, _tiny_sites(), job)
    assert len(table) == 2 * 3  # 2 zones x 3 possible start hours

    a_best = table[(table["zone"] == "A") & (table["start_ts"] == ts[1])].iloc[0]
    # 10 kW x PUE 1.0 x 2 h = 20 kWh at 50 EUR/MWh = 1.00 EUR; 20 kWh x 10 g = 0.2 kg
    assert a_best["cost_eur"] == pytest.approx(1.0)
    assert a_best["co2_kg"] == pytest.approx(0.2)

    b_any = table[table["zone"] == "B"].iloc[0]
    # 10 kW x PUE 2.0 x 2 h = 40 kWh at 10 EUR/MWh = 0.40 EUR; 40 kWh x 500 g = 20 kg
    assert b_any["cost_eur"] == pytest.approx(0.4)
    assert b_any["co2_kg"] == pytest.approx(20.0)


def test_rank_follows_the_weights():
    frame, ts = _tiny_frame()
    job = Job(power_kw=10, duration_h=2, earliest_start=ts[0], deadline=ts[-1] + pd.Timedelta(hours=1))
    cheapest = rank(job, Weights(price=1, carbon=0, wear=0), frame, _tiny_sites(), wear_v0)
    greenest = rank(job, Weights(price=0, carbon=1, wear=0), frame, _tiny_sites(), wear_v0)
    assert list(cheapest.columns) == RANK_COLUMNS
    assert cheapest.iloc[0]["zone"] == "B"
    assert greenest.iloc[0]["zone"] == "A"


def test_scale_gives_0_to_1_and_ignores_rounding_noise():
    assert _scale(pd.Series([10.0, 20.0, 15.0])).tolist() == [0.0, 1.0, 0.5]
    assert _scale(pd.Series([5.0, 5.0])).tolist() == [0.0, 0.0]
    # 0.1 + 0.2 is not exactly 0.3 in a computer. Such a small difference is not a real difference.
    noisy = pd.Series([0.3, 0.1 + 0.2, 0.3])
    assert noisy.nunique() == 2
    assert _scale(noisy).tolist() == [0.0, 0.0, 0.0]


def test_rounding_noise_in_one_factor_does_not_decide_the_ranking():
    """The wear is the same for every start hour, but for rounding noise. The cheapest hour must win."""
    start = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    table = pd.DataFrame({"zone": "A", "start_ts": start, "cost_eur": [3.0, 1.0, 2.0], "co2_kg": 1.0,
                          "wear_eur": [0.3, 0.1 + 0.2, 0.3 - 1e-15], "wear_kg_co2e": 0.0})
    best = score(table, Weights(price=1, carbon=1, wear=1)).iloc[0]
    assert best["cost_eur"] == 1.0


def test_has_room_counts_the_load_of_the_other_customers():
    sites = pd.DataFrame({"zone": ["A", "B"], "capacity_kw": [500.0, 100.0]})
    # No load column: the other customers use half of each site. A has 250 kW free, B has 50 kW free.
    assert has_room(sites, 50.0).tolist() == [True, True]
    assert has_room(sites, 60.0).tolist() == [True, False]
    # With a load column. A job that fills the site exactly still fits, also with rounding noise in the load.
    assert has_room(sites.assign(base_load_kw=[450.00000000000006, 50.0]), 50.0).tolist() == [True, True]
    assert has_room(sites.assign(base_load_kw=[450.1, 50.0]), 50.0).tolist() == [False, True]


def test_rank_leaves_out_a_site_that_is_full():
    frame, ts = _tiny_frame()
    job = Job(power_kw=60, duration_h=2, earliest_start=ts[0], deadline=ts[-1] + pd.Timedelta(hours=1))
    cheapest = Weights(price=1, carbon=0, wear=0)
    # Site B is the cheapest, but it has only 50 kW free. Site A has 250 kW free.
    table = rank(job, cheapest, frame, _tiny_sites().assign(capacity_kw=[500.0, 100.0]), wear_v0)
    assert set(table["zone"]) == {"A"}
    with pytest.raises(ValueError, match="free capacity"):
        rank(job, cheapest, frame, _tiny_sites(), wear_v0)  # both sites have only 50 kW free


def test_a_window_with_a_missing_hour_is_dropped():
    frame, ts = _tiny_frame()
    frame = frame[~((frame["zone"] == "A") & (frame["ts"] == ts[1]))]
    job = Job(power_kw=10, duration_h=2, earliest_start=ts[0], deadline=ts[-1] + pd.Timedelta(hours=1))
    table = candidates(frame, _tiny_sites(), job)
    assert table[table["zone"] == "A"]["start_ts"].tolist() == [ts[2]]


def test_persistence_forecast_uses_only_old_values():
    grid = make_mock_grid(days=4)
    made_at = pd.Timestamp("2026-11-03 12:00", tz="UTC")
    forecast = persistence_forecast(grid, made_at, horizons=range(1, 25), latency_h=2)
    assert list(forecast.columns) == FORECAST_COLUMNS
    assert len(forecast) == 24 * len(ZONES)

    one = forecast[(forecast["zone"] == "FR") & (forecast["horizon_h"] == 3)].iloc[0]
    # Target 15:00 on day 3. The newest known 15:00 value is from day 2 (24 h before).
    source = grid[(grid["zone"] == "FR") & (grid["ts"] == pd.Timestamp("2026-11-02 15:00", tz="UTC"))].iloc[0]
    assert one["ci_g_kwh"] == pytest.approx(source["ci_g_kwh"])

    late = forecast[(forecast["zone"] == "FR") & (forecast["horizon_h"] == 23)].iloc[0]
    # Target 11:00 on day 4. 24 h before is 11:00 on day 3: only 1 h old, not known yet. Use 48 h.
    source = grid[(grid["zone"] == "FR") & (grid["ts"] == pd.Timestamp("2026-11-02 11:00", tz="UTC"))].iloc[0]
    assert late["ci_g_kwh"] == pytest.approx(source["ci_g_kwh"])


def test_mae():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert mae([1, np.nan], [3, 1]) == pytest.approx(2.0)
