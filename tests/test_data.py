import pandas as pd
import pytest

from src import rebase
from src.build_grid import carbon_intensity, load_emission_factors


def test_emission_factor_table_is_complete():
    factors = load_emission_factors()
    assert factors.index.is_unique
    assert factors.at["fossil_hard_coal", "g_co2e_kwh"] == 820   # IPCC AR5 Annex III
    assert factors.at["nuclear", "g_co2e_kwh"] == 12
    assert set(factors["basis"]) <= {"ipcc", "ipcc_proxy", "assumption"}


def test_a_zone_can_have_its_own_emission_factor():
    # Sweden reports its biomass as `other`. Electricity Maps has a value for that. The other zones keep the default.
    assert load_emission_factors("SE-SE3").at["other", "g_co2e_kwh"] == 258
    assert load_emission_factors("SE-SE3").at["other", "basis"] == "electricity_maps"
    for zone in (None, "DE-LU", "PL"):
        factors = load_emission_factors(zone)
        assert factors.index.is_unique
        assert factors.at["other", "g_co2e_kwh"] == 700
    # Only the row of `other` is different.
    same = load_emission_factors("SE-SE3").drop(index="other").drop(columns="zone")
    pd.testing.assert_frame_equal(same.sort_index(), load_emission_factors().drop(index="other").drop(columns="zone").sort_index())


def test_carbon_intensity_by_hand():
    hours = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    generation = pd.DataFrame(
        {"fossil_hard_coal": [100.0, 0.0, 50.0], "nuclear": [100.0, 200.0, 50.0], "hydro_pumped_storage": [500.0, 0.0, 0.0]},
        index=hours,
    )
    ci = carbon_intensity(generation, load_emission_factors())
    # Hour 0: (100 x 820 + 100 x 12) / 200 = 416. Storage is not counted.
    assert ci.iloc[0] == pytest.approx(416.0)
    # Hour 1: only nuclear.
    assert ci.iloc[1] == pytest.approx(12.0)


def test_carbon_intensity_is_empty_when_most_generation_is_missing():
    hours = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    generation = pd.DataFrame({"nuclear": [100.0, 100.0, 100.0, 5.0]}, index=hours)
    ci = carbon_intensity(generation, load_emission_factors())
    assert ci.iloc[:3].notna().all()
    assert pd.isna(ci.iloc[3])


def test_carbon_intensity_stops_for_an_unknown_fuel():
    hours = pd.date_range("2026-01-01", periods=1, freq="h", tz="UTC")
    with pytest.raises(ValueError, match="No emission factor"):
        carbon_intensity(pd.DataFrame({"magic": [1.0]}, index=hours), load_emission_factors())


def test_read_values_parses_the_api_format(monkeypatch):
    answer = {"points": [
        {"valid_time": "2026-12-01T00:00:00Z", "value": 10.0, "knowledge_time": "x", "annotation": None},
        {"valid_time": "2026-12-01T00:15:00Z", "value": 20.0, "knowledge_time": "x", "annotation": None},
    ]}
    monkeypatch.setattr(rebase, "get_json", lambda path, params=None: answer)
    start = pd.Timestamp("2026-12-01", tz="UTC")
    values = rebase.read_values("SE-SE3", "price.x", start, start + pd.Timedelta(hours=1))
    assert values.tolist() == [10.0, 20.0]
    assert str(values.index.tz) == "UTC"
    assert values.resample("h").mean().iloc[0] == pytest.approx(15.0)


def test_read_values_with_no_points(monkeypatch):
    monkeypatch.setattr(rebase, "get_json", lambda path, params=None: {"points": []})
    start = pd.Timestamp("2026-12-01", tz="UTC")
    assert rebase.read_values("SE-SE3", "price.x", start, start).empty
