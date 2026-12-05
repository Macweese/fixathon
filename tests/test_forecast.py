import subprocess
import sys

import numpy as np
import pandas as pd

from src.contracts import FORECAST_COLUMNS, ROOT
from src.forecast import (
    DECISION_HOUR_UTC,
    FEATURES,
    LATENCY_H,
    backtest,
    decision_time,
    hours_of_planned_day,
    scores,
    zone_features,
)
from src.mock import make_mock_grid

DECISION = pd.Timedelta(hours=DECISION_HOUR_UTC)


def test_decision_time_is_the_day_before_at_the_decision_hour():
    # 23:00 UTC on 9 November is 00:00 on 10 November in Central European time.
    ts = pd.DatetimeIndex(["2026-11-09 22:00", "2026-11-09 23:00", "2026-11-10 22:00"], tz="UTC")
    made_at = decision_time(ts)
    assert list(made_at) == [pd.Timestamp("2026-11-08", tz="UTC") + DECISION,
                             pd.Timestamp("2026-11-09", tz="UTC") + DECISION,
                             pd.Timestamp("2026-11-09", tz="UTC") + DECISION]


def test_a_market_day_has_24_hours_but_23_or_25_when_the_clocks_change():
    # The plan that is made on 28 March 2026 is for 29 March: the clocks go forward, so the day has 23 hours.
    # The plan that is made on 24 October 2026 is for 25 October: the clocks go back, so the day has 25 hours.
    made_at = pd.DatetimeIndex(["2026-03-28", "2026-07-01", "2026-10-24", "2026-12-01"], tz="UTC") + DECISION
    assert list(hours_of_planned_day(made_at)) == [23, 24, 25, 24]
    # The hours that have this decision time are the same number.
    hours = pd.date_range("2026-03-27", "2026-03-31", freq="h", tz="UTC")
    assert (decision_time(hours) == made_at[0]).sum() == 23


def test_features_do_not_see_the_future():
    """Change every carbon value that is not known at one decision time. The features must stay the same."""
    grid = make_mock_grid(days=20)
    zone_grid = grid[grid["zone"] == "FR"]
    made_at = pd.Timestamp("2026-11-15", tz="UTC") + DECISION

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
    # The plan is made at 16:00 UTC for the next market day: 7 to 30 hours ahead in winter.
    assert result["horizon_h"].between(24 - DECISION_HOUR_UTC - 2, 48 - DECISION_HOUR_UTC).all()
    # Only full market days are in the test. The mock data ends at midnight UTC, so its last day is cut short.
    assert (result.groupby(["zone", "made_at"]).size() == 24).all()
    assert result.groupby("zone")["made_at"].nunique().eq(3).all()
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


def test_the_code_of_the_app_loads_without_lightgbm():
    """The app imports these files to show a saved forecast. It trains no model.

    On a Mac, LightGBM does not load without the library "libomp". The app must start there too.
    So no file may import LightGBM at the top: only the function that trains a model imports it.
    """
    code = "import sys; sys.modules['lightgbm'] = None; import src.forecast, src.replay, src.rank, src.advice, src.mock"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
