import pandas as pd

from src.advice import best_per_site, change_pct, explain, reference_row

CITY = {"DE-LU": "Frankfurt", "NO-NO1": "Oslo"}
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def _table():
    return pd.DataFrame({
        "zone": ["NO-NO1", "DE-LU", "DE-LU", "NO-NO1"],
        "start_ts": [T0 + pd.Timedelta(hours=2), T0 + pd.Timedelta(hours=1), T0, T0],
        "cost_eur": [50.0, 90.0, 100.0, 60.0],
        "co2_kg": [10.0, 180.0, 200.0, 12.0],
        "wear_eur": [5.0, 50.0, 50.0, 5.0],
    })


def test_reference_is_the_home_site_at_the_earliest_start():
    reference = reference_row(_table())
    assert reference["zone"] == "DE-LU" and reference["start_ts"] == T0
    assert reference_row(_table().query("zone != 'DE-LU'")) is None


def test_best_per_site_keeps_the_first_row_of_each_site():
    best = best_per_site(_table())
    assert list(best["zone"]) == ["NO-NO1", "DE-LU"]
    assert list(best["cost_eur"]) == [50.0, 90.0]


def test_explain_gives_the_change_for_each_factor():
    table = _table()
    text = explain(table.iloc[0], reference_row(table), CITY)
    assert text == ("Compared with Frankfurt at the earliest start, this choice has "
                    "50 % less electricity cost, 95 % less CO2, 90 % less hardware wear.")


def test_explain_when_the_reference_is_the_best_choice():
    table = _table()
    reference = reference_row(table)
    assert "already the best choice" in explain(reference, reference, CITY)


def test_change_pct_has_no_result_for_a_zero_reference():
    assert change_pct(5.0, 10.0) == -50.0
    assert pd.isna(change_pct(5.0, 0.0))
