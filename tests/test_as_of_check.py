"""Tests for src/as_of_check.py: the forecast test with the data as it was at the decision time. No network."""

import numpy as np
import pandas as pd
import pytest

from src import as_of_check
from src.as_of_check import (
    KNOWN_HOURS,
    READ_HOURS,
    completeness,
    errors,
    known_carbon,
    read_days,
    retest,
    with_inputs,
)
from src.build_grid import load_emission_factors
from src.forecast import FEATURES, LATENCY_H, planned_days, walk_forward, zone_features
from src.mock import make_mock_grid

HOUR = pd.Timedelta(hours=1)
DECISION = pd.Timestamp("2026-11-18 16:00", tz="UTC")
FACTORS = load_emission_factors("DE-LU")
GAS, WIND = FACTORS.at["fossil_gas", "g_co2e_kwh"], FACTORS.at["wind_onshore", "g_co2e_kwh"]


def known_hours(decision: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(decision - (READ_HOURS - 1) * HOUR, decision - LATENCY_H * HOUR, freq="h")


def points(leave_out=()) -> pd.DataFrame:
    """Return 100 MW of gas and 100 MW of wind for each quarter-hour before the decision time.

    `leave_out`: pairs (fuel, time) that have no value, as if they came late.
    """
    times = pd.date_range(DECISION - READ_HOURS * HOUR, DECISION - pd.Timedelta(minutes=15), freq="15min")
    rows = [{"decision": DECISION, "fuel": fuel, "valid_time": time, "value": 100.0}
            for fuel in ["fossil_gas", "wind_onshore"] for time in times if (fuel, time) not in leave_out]
    return pd.DataFrame(rows)


def history() -> pd.DataFrame:
    hours = pd.date_range(DECISION - pd.Timedelta(days=10), DECISION, freq="h")
    return pd.DataFrame({"fossil_gas": 100.0, "wind_onshore": 100.0}, index=hours)


def quarter_hours(hour: pd.Timestamp, minutes) -> set:
    return {hour + pd.Timedelta(minutes=minute) for minute in minutes}


def test_known_carbon_has_the_24_hours_that_the_model_uses():
    known = known_carbon(points(), history(), FACTORS)
    assert list(known["ts"]) == list(known_hours(DECISION))
    assert len(known) == KNOWN_HOURS
    assert known["complete"].all()
    assert np.allclose(known["as_of"], (GAS + WIND) / 2)


def test_an_hour_with_a_missing_fuel_is_not_complete():
    hour = DECISION - 5 * HOUR
    late = {("fossil_gas", time) for time in quarter_hours(hour, [0, 15, 30, 45])}
    known = known_carbon(points(leave_out=late), history(), FACTORS).set_index("ts")
    assert not known.at[hour, "complete"]
    assert known["complete"].sum() == KNOWN_HOURS - 1
    # The carbon intensity of this hour is wrong: it is the value of wind only. So the check is necessary.
    assert np.isclose(known.at[hour, "as_of"], WIND)


def test_an_hour_with_only_some_quarter_hours_is_not_complete():
    hour = DECISION - LATENCY_H * HOUR
    late = {("wind_onshore", time) for time in quarter_hours(hour, [30, 45])}
    known = known_carbon(points(leave_out=late), history(), FACTORS).set_index("ts")
    assert not known.at[hour, "complete"]
    assert known["complete"].sum() == KNOWN_HOURS - 1


def test_with_inputs_gives_the_inputs_of_the_normal_test_when_the_data_did_not_change():
    features = zone_features(make_mock_grid(days=20).query("zone == 'PL'"))
    decision = planned_days(features)[-1]
    test = features[features["made_at"] == decision]
    seen = features["ci_actual"].reindex(known_hours(decision))
    pd.testing.assert_frame_equal(with_inputs(test, seen, features["ci_actual"])[FEATURES], test[FEATURES])


def test_with_inputs_uses_older_values_when_a_known_hour_has_no_value():
    features = zone_features(make_mock_grid(days=20).query("zone == 'PL'"))
    ci = features["ci_actual"]
    decision = planned_days(features)[-1]
    test = features[features["made_at"] == decision]
    newest, before_it = decision - LATENCY_H * HOUR, decision - (LATENCY_H + 1) * HOUR
    seen = ci.reindex(known_hours(decision))
    seen[newest] = np.nan                                                      # this hour was not complete
    out = with_inputs(test, seen, ci)
    assert (out["ci_last"] == ci[before_it]).all()                             # the newest hour that has a value
    same_hour_next_day = newest + 24 * HOUR
    assert out.at[same_hour_next_day, "ci_same_hour"] == ci[newest - 24 * HOUR]  # one more day back
    unchanged = out.index != same_hour_next_day
    assert (out.loc[unchanged, "ci_same_hour"] == test.loc[unchanged, "ci_same_hour"]).all()


def test_retest_is_the_normal_test_when_the_data_did_not_change():
    features = zone_features(make_mock_grid(days=30).query("zone == 'PL'"))
    known = pd.concat([
        pd.DataFrame({"decision": decision, "ts": known_hours(decision), "complete": True,
                      "as_of": features["ci_actual"].reindex(known_hours(decision)).to_numpy()})
        for decision in planned_days(features)[-2:]
    ])
    result = retest(features, known)
    normal = walk_forward(features, days=2)
    for name in ["newest", "as_of", "checked"]:
        np.testing.assert_allclose(result.loc[result["inputs"] == name, "ci_g_kwh"], normal["ci_g_kwh"])


def test_errors_counts_only_the_hours_that_all_three_kinds_of_inputs_have():
    hours = pd.date_range("2026-11-19", periods=4, freq="h", tz="UTC")
    rows = pd.DataFrame({"ci_actual": 100.0, "ci_same_hour": [110.0, 120.0, 130.0, 140.0],
                         "ci_g_kwh": [101.0, 102.0, 103.0, 104.0]}, index=hours)
    checked = rows.copy()
    checked.loc[hours[3], "ci_same_hour"] = np.nan                             # the simple rule has no value here
    result = pd.concat([rows.assign(inputs="newest"), rows.assign(inputs="as_of"), checked.assign(inputs="checked")])
    out = errors(result)
    assert out["hours"] == 3
    # The fourth hour is not counted for "newest" and "as_of" either. So the three errors are equal here.
    assert out["rule_newest"] == out["rule_as_of"] == out["rule_checked"] == 20.0
    assert out["model_newest"] == out["model_as_of"] == out["model_checked"] == 2.0


def test_completeness_counts_the_days_and_hours_that_were_not_complete():
    days = [DECISION, DECISION + 24 * HOUR]
    known = pd.concat([pd.DataFrame({"decision": day, "ts": known_hours(day), "as_of": 100.0, "complete": True})
                       for day in days], ignore_index=True)
    known.loc[0, ["as_of", "complete"]] = [50.0, False]                        # a wrong value in an hour that was not complete
    known.loc[1, "as_of"] = 103.0                                              # a complete hour: corrected later by 3
    newest = pd.Series(100.0, index=pd.date_range(DECISION - 2 * 24 * HOUR, DECISION + 24 * HOUR, freq="h"))
    out = completeness(known, newest)
    assert (out["days"], out["days_not_complete"], out["hours"], out["hours_not_complete"]) == (2, 1, 48, 1)
    # Only the complete hours count as later corrections.
    assert out["change_max"] == 3.0
    assert np.isclose(out["change_mean"], 3.0 / 47)


def test_read_days_stops_when_a_decision_time_has_no_values(monkeypatch):
    empty_day = DECISION + 24 * HOUR
    monkeypatch.setattr(as_of_check, "read_as_of",
                        lambda zone, decision: points().iloc[0:0] if decision == empty_day else points())
    assert read_days("DE-LU", pd.DatetimeIndex([DECISION]))["decision"].nunique() == 1
    with pytest.raises(ValueError, match="2026-11-19 16:00"):
        read_days("DE-LU", pd.DatetimeIndex([DECISION, empty_day]))
