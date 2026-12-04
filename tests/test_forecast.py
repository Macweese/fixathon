import numpy as np
import pandas as pd

from src.contracts import FORECAST_COLUMNS
from src.forecast import (
    DECISION_HOUR_UTC,
    FEATURES,
    LATENCY_H,
    backtest,
    decision_time,
    scores,
    zone_features,
)
from src.mock import make_mock_grid


def test_decision_time_is_the_day_before_at_13_utc():
    # 23:00 UTC on 9 November is 00:00 on 10 November in Central European time.
    ts = pd.DatetimeIndex(["2026-11-09 22:00", "2026-11-09 23:00", "2026-11-10 22:00"], tz="UTC")
    made_at = decision_time(ts)
    assert list(made_at) == [pd.Timestamp("2026-11-08 13:00", tz="UTC"),
                             pd.Timestamp("2026-11-09 13:00", tz="UTC"),
                             pd.Timestamp("2026-11-09 13:00", tz="UTC")]


def test_features_do_not_see_the_future():
    """Change every carbon value that is not known at one decision time. The features must stay the same."""
    grid = make_mock_grid(days=20)
    zone_grid = grid[grid["zone"] == "FR"]
    made_at = pd.Timestamp("2026-11-15 13:00", tz="UTC")

    changed = zone_grid.copy()
    unknown = changed["ts"] > made_at - pd.Timedelta(hours=LATENCY_H)
    changed.loc[unknown, "ci_g_kwh"] = 99_999.0
    changed.loc[unknown, "temp_c"] = 99.0

    before, after = zone_features(zone_grid), zone_features(changed)
    day = before["made_at"] == made_at
    assert day.sum() == 24
    pd.testing.assert_frame_equal(before.loc[day, FEATURES], after.loc[day, FEATURES])
    pd.testing.assert_series_equal(before.loc[day, "temp_c"], after.loc[day, "temp_c"])


def test_backtest_has_the_forecast_format():
    grid = make_mock_grid(days=30)
    result = backtest(grid, days=3)
    assert list(result.columns[: len(FORECAST_COLUMNS)]) == FORECAST_COLUMNS
    assert result["is_mock"].all()
    assert result["ci_g_kwh"].notna().all()
    # The plan is made at 13:00 UTC for the next market day: 10 to 33 hours ahead in winter.
    assert result["horizon_h"].between(24 - DECISION_HOUR_UTC - 2, 48 - DECISION_HOUR_UTC).all()
    # The price is the known day-ahead price, not a forecast.
    merged = result.merge(grid, on=["ts", "zone"], suffixes=("", "_grid"))
    assert np.allclose(merged["price_eur_mwh"], merged["price_eur_mwh_grid"])
    assert set(scores(result).columns) >= {"zone", "mae_baseline", "mae_model"}


def test_model_learns_a_link_between_price_and_carbon():
    """Mock data where the carbon intensity follows the price. The model must beat the baseline."""
    grid = make_mock_grid(days=40)
    grid["ci_g_kwh"] = 3.0 * grid["price_eur_mwh"] + 20.0
    table = scores(backtest(grid, days=5))
    assert (table["mae_model"] < 0.5 * table["mae_baseline"]).all()
