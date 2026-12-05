"""Tests for the 15-minute slot table. They run offline: the readers are replaced by small hand-made data."""

import numpy as np
import pandas as pd
import pytest

from src import build_grid
from src.build_grid import (
    GENERATION,
    PRICE,
    build_slots,
    fill_gaps,
    load_emission_factors,
    read_whole_period,
    time_step,
)
from src.contracts import ROUTER_ZONES, SLOT_COLUMNS

START = pd.Timestamp("2026-11-10 00:00", tz="UTC")
END = pd.Timestamp("2026-11-12 00:00", tz="UTC")   # two days: 192 slots for each zone
FIRST = START - pd.Timedelta(days=1)               # the build reads one day more
ZONES = ["SE-SE3", "PL"]                           # SE-SE3 has 15-minute prices here, PL has hourly prices


def slot_price(index):
    """A price that is different in every 15-minute slot: 0, 1, 2, ... counted from FIRST."""
    return ((index - FIRST) / pd.Timedelta(minutes=15)).to_numpy(float)


def hour_number(index):
    """0, 1, 2, ... for each hour, counted from FIRST."""
    return ((index - FIRST) / pd.Timedelta(hours=1)).to_numpy(float)


def coal_mw(index):
    """Coal generation that follows the hour of the day, so each hour has its own carbon intensity."""
    return 10.0 + index.hour.to_numpy(float)


def expected_ci(index):
    """Carbon intensity by hand: coal (820) and 100 MW of nuclear (12)."""
    coal = coal_mw(index)
    return (coal * 820 + 100 * 12) / (coal + 100)


@pytest.fixture
def fake_sources(monkeypatch):
    """Replace the three readers. Return a dict: put timestamps in it to make a value missing at the source."""
    missing = {"price": [], "coal": [], "nuclear": [], "temp": [], "no_price_zone": None}

    def fake_list_series(zone):
        names = [PRICE, GENERATION + "fossil_hard_coal", GENERATION + "nuclear"]
        return pd.DataFrame({"name": names, "provider": "entsoe", "data_type": "x"})

    def fake_read_values(zone, name, start, end, provider="entsoe"):
        if name == PRICE:
            if zone == missing["no_price_zone"]:
                return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=name)
            index = pd.date_range(start, end, freq="15min" if zone == "SE-SE3" else "h")
            values = slot_price(index) if zone == "SE-SE3" else 100 + hour_number(index)
            return pd.Series(values, index=index, name=name).drop(missing["price"], errors="ignore")
        index = pd.date_range(start, end, freq="h")
        if name.endswith("fossil_hard_coal"):
            return pd.Series(coal_mw(index), index=index, name=name).drop(missing["coal"], errors="ignore")
        return pd.Series(100.0, index=index, name=name).drop(missing["nuclear"], errors="ignore")

    def fake_read_temperature(lat, lon, start, end):
        index = pd.date_range(start.floor("D"), end, freq="h")
        return pd.Series(hour_number(index) / 10, index=index, name="temp_c").drop(missing["temp"], errors="ignore")

    monkeypatch.setattr(build_grid, "ROUTER_ZONES", ZONES)
    monkeypatch.setattr(build_grid, "list_series", fake_list_series)
    monkeypatch.setattr(build_grid, "read_values", fake_read_values)
    monkeypatch.setattr(build_grid, "read_temperature", fake_read_temperature)
    return missing


def zone_rows(slots, zone):
    return slots[slots["zone"] == zone].set_index("ts")


# --- fill_gaps ---------------------------------------------------------------------------------


def test_time_step_is_the_most_common_step():
    index = pd.date_range("2026-11-10", periods=10, freq="15min", tz="UTC").delete(4)  # one value is missing
    assert time_step(pd.Series(1.0, index=index)) == pd.Timedelta(minutes=15)
    hourly = pd.date_range("2026-11-10", periods=10, freq="h", tz="UTC")
    assert time_step(pd.Series(1.0, index=hourly)) == pd.Timedelta(hours=1)


def test_short_gap_is_interpolated_in_time():
    index = pd.date_range("2026-11-10", periods=48, freq="h", tz="UTC")
    values = pd.Series(np.arange(48.0) ** 2, index=index)
    values.iloc[30:33] = np.nan  # 3 hours: still a short gap
    filled, was_empty = fill_gaps(values, "interpolate")
    # A straight line from 29^2 = 841 to 33^2 = 1089: the step is 62.
    assert filled.iloc[30:33].tolist() == pytest.approx([903.0, 965.0, 1027.0])
    assert was_empty.sum() == 3 and was_empty.iloc[30:33].all()
    assert filled.drop(index[30:33]).equals(values.drop(index[30:33]))  # the other values do not change


def test_short_gap_is_forward_filled_for_carbon():
    index = pd.date_range("2026-11-10", periods=48, freq="h", tz="UTC")
    values = pd.Series(np.arange(48.0), index=index)
    values.iloc[30:33] = np.nan
    filled, was_empty = fill_gaps(values, "ffill")
    assert filled.iloc[30:33].tolist() == [29.0, 29.0, 29.0]
    assert was_empty.sum() == 3


def test_long_gap_takes_the_same_slot_one_day_earlier():
    index = pd.date_range("2026-11-10", periods=3 * 96, freq="15min", tz="UTC")
    values = pd.Series(np.arange(3 * 96.0), index=index)
    values.iloc[120:133] = np.nan  # 13 slots = 3 h 15 min: a long gap
    for method in ("interpolate", "ffill"):
        filled, was_empty = fill_gaps(values, method)
        assert filled.iloc[120:133].tolist() == list(np.arange(120.0, 133.0) - 96)
        assert was_empty.sum() == 13


def test_twelve_slots_is_a_short_gap_and_thirteen_is_long():
    index = pd.date_range("2026-11-10", periods=3 * 96, freq="15min", tz="UTC")
    values = pd.Series(np.arange(3 * 96.0), index=index)
    values.iloc[120:132] = np.nan  # 12 slots = 3 hours
    filled, _ = fill_gaps(values, "interpolate")
    assert filled.iloc[120:132].tolist() == pytest.approx(list(np.arange(120.0, 132.0)))  # the line, not the day before


def test_gap_longer_than_a_day_takes_the_last_day_that_has_values():
    index = pd.date_range("2026-11-10", periods=4 * 24, freq="h", tz="UTC")
    values = pd.Series(np.arange(4 * 24.0), index=index)
    values.iloc[24:54] = np.nan  # 30 hours
    filled, _ = fill_gaps(values, "interpolate")
    assert filled.iloc[24:48].tolist() == list(np.arange(0.0, 24.0))  # one day earlier
    assert filled.iloc[48:54].tolist() == list(np.arange(0.0, 6.0))   # two days earlier: one day earlier is empty too


def test_gap_with_no_earlier_day_stays_empty():
    index = pd.date_range("2026-11-10", periods=48, freq="h", tz="UTC")
    values = pd.Series(np.arange(48.0), index=index)
    values.iloc[0:2] = np.nan
    filled, was_empty = fill_gaps(values, "interpolate")
    assert filled.iloc[0:2].isna().all()  # we do not invent a value
    assert was_empty.iloc[0:2].all()


# --- build_slots -------------------------------------------------------------------------------


def test_slot_table_has_the_agreed_format(fake_sources):
    slots = build_slots(START, END)
    assert list(slots.columns) == SLOT_COLUMNS
    assert len(slots) == 2 * 192
    assert not slots.isna().any().any()
    assert slots["zone"].tolist() == ["PL"] * 192 + ["SE-SE3"] * 192  # sorted by zone
    for zone in ZONES:
        ts = zone_rows(slots, zone).index
        assert ts.equals(pd.date_range(START, END - pd.Timedelta(minutes=15), freq="15min"))  # every slot, sorted
    assert not slots["is_mock"].any()
    assert not slots["filled"].any()  # nothing was missing at the source
    assert slots["filled"].dtype == bool and slots["is_mock"].dtype == bool


def test_15_minute_prices_are_kept(fake_sources):
    rows = zone_rows(build_slots(START, END), "SE-SE3")
    # Every slot keeps its own price. An hourly mean would give the same value four times.
    assert rows["spot_eur_mwh"].tolist() == list(slot_price(rows.index))
    assert rows["spot_eur_mwh"].iloc[:4].tolist() == [96.0, 97.0, 98.0, 99.0]


def test_hourly_prices_are_repeated_over_four_slots(fake_sources):
    rows = zone_rows(build_slots(START, END), "PL")
    assert rows["spot_eur_mwh"].iloc[:8].tolist() == [124.0] * 4 + [125.0] * 4  # hour 24 and 25 from FIRST
    assert rows["spot_eur_mwh"].tolist() == list(100 + hour_number(rows.index.floor("h")))


def test_carbon_and_temperature_are_hourly_values_repeated(fake_sources):
    rows = zone_rows(build_slots(START, END), "SE-SE3")
    assert rows["ci_g_kwh"].to_numpy() == pytest.approx(expected_ci(rows.index))
    assert rows["temp_c"].to_numpy() == pytest.approx(hour_number(rows.index.floor("h")) / 10)
    assert rows["ci_g_kwh"].iloc[0:4].nunique() == 1 and rows["temp_c"].iloc[0:4].nunique() == 1


def test_short_gaps_are_filled_and_flagged(fake_sources):
    price_gap = pd.date_range("2026-11-10 05:00", periods=6, freq="15min", tz="UTC")   # 1.5 hours of prices
    temp_gap = pd.date_range("2026-11-11 10:00", periods=2, freq="h", tz="UTC")        # 2 hours of temperature
    coal_gap = pd.date_range("2026-11-11 20:00", periods=3, freq="h", tz="UTC")        # 3 hours of generation
    fake_sources["price"] = list(price_gap) + [pd.Timestamp("2026-11-10 05:00", tz="UTC")]
    fake_sources["temp"] = list(temp_gap)
    fake_sources["coal"] = fake_sources["nuclear"] = list(coal_gap)
    rows = zone_rows(build_slots(START, END), "SE-SE3")

    # Price: a straight line. The fake price is a straight line too, so the filled values are the true ones.
    assert rows.loc[price_gap, "spot_eur_mwh"].tolist() == pytest.approx(list(slot_price(price_gap)))
    # Temperature: a straight line between the hours, and the four slots of an hour share the value.
    temp_slots = pd.date_range(temp_gap[0], periods=8, freq="15min")
    assert rows.loc[temp_slots, "temp_c"].to_numpy() == pytest.approx(hour_number(temp_slots.floor("h")) / 10)
    # Carbon: the value of the last hour before the gap (19:00), repeated.
    ci_slots = pd.date_range(coal_gap[0], periods=12, freq="15min")
    before = expected_ci(pd.DatetimeIndex([pd.Timestamp("2026-11-11 19:00", tz="UTC")]))[0]
    assert rows.loc[ci_slots, "ci_g_kwh"].tolist() == pytest.approx([before] * 12)

    # The flag is True in the filled rows and only there: 6 + 8 + 12 slots.
    assert rows["filled"].sum() == 26
    assert rows.loc[price_gap, "filled"].all() and rows.loc[temp_slots, "filled"].all() and rows.loc[ci_slots, "filled"].all()
    assert not rows.isna().any().any()


def test_long_gap_is_filled_from_the_day_before_and_flagged(fake_sources):
    gap = pd.date_range("2026-11-11 00:00", periods=96, freq="15min", tz="UTC")  # one whole day of prices
    fake_sources["price"] = list(gap)
    slots = build_slots(START, END)
    rows = zone_rows(slots, "SE-SE3")
    assert rows.loc[gap, "spot_eur_mwh"].tolist() == list(slot_price(gap) - 96)  # the same slot one day earlier
    assert rows.loc[gap, "filled"].all() and rows["filled"].sum() == 96
    # PL has hourly prices: the missing day is 24 hourly values there, each repeated over four slots.
    poland = zone_rows(slots, "PL")
    assert poland.loc[gap, "spot_eur_mwh"].tolist() == list(100 + hour_number(gap.floor("h")) - 24)
    assert poland["filled"].sum() == 96


def test_long_gap_on_the_first_day_uses_the_extra_day_before_the_start(fake_sources):
    gap = pd.date_range(START, periods=5, freq="h", tz="UTC")
    fake_sources["temp"] = list(gap)
    rows = zone_rows(build_slots(START, END), "SE-SE3")
    assert rows.loc[gap, "temp_c"].to_numpy() == pytest.approx((hour_number(gap) - 24) / 10)
    assert rows["filled"].sum() == 20


def test_build_stops_when_a_whole_series_is_missing(fake_sources):
    fake_sources["no_price_zone"] = "PL"
    with pytest.raises(ValueError, match="PL: the price series is empty"):
        build_slots(START, END)


def test_build_stops_when_a_gap_cannot_be_filled(fake_sources):
    # The temperature is missing from the first hour that we read, so no earlier day has it.
    fake_sources["temp"] = list(pd.date_range(FIRST, START + pd.Timedelta(hours=5), freq="h"))
    with pytest.raises(ValueError, match="still empty"):
        build_slots(START, END)


# --- read_whole_period -------------------------------------------------------------------------


def test_read_whole_period_asks_again_when_the_api_cuts_the_range(monkeypatch):
    calls = []

    def cut_read_values(zone, name, start, end, provider="entsoe"):
        calls.append(start)
        index = pd.date_range(start, end, freq="h")[:30]  # the API gives at most 30 values
        return pd.Series(hour_number(index), index=index, name=name)

    monkeypatch.setattr(build_grid, "read_values", cut_read_values)
    values = read_whole_period("SE-SE3", PRICE, FIRST, END)
    assert values.index.equals(pd.date_range(FIRST, END, freq="h"))  # the whole period, each hour once
    assert values.tolist() == list(hour_number(values.index))
    assert len(calls) == 3


def test_read_whole_period_stops_when_the_source_has_no_later_values(monkeypatch):
    calls = []
    last = START + pd.Timedelta(hours=6)

    def short_read_values(zone, name, start, end, provider="entsoe"):
        calls.append(start)
        index = pd.date_range(start, last, freq="h")
        return pd.Series(1.0, index=index, name=name)

    monkeypatch.setattr(build_grid, "read_values", short_read_values)
    values = read_whole_period("SE-SE3", PRICE, FIRST, END)
    assert values.index.max() == last
    assert len(calls) == 2  # one more request, then it stops


# --- emission factors of the new zones -----------------------------------------------------------

# The fuels that the Rebase API lists for each router zone (read on 2026-12-05).
FUELS_SEEN = {
    "SE-SE1": ["hydro_water_reservoir", "other", "solar", "wind_onshore"],
    "SE-SE2": ["fossil_gas", "hydro_water_reservoir", "other", "solar", "wind_onshore"],
    "SE-SE3": ["fossil_gas", "hydro_water_reservoir", "marine", "nuclear", "other", "solar", "wind_onshore"],
    "SE-SE4": ["fossil_gas", "hydro_water_reservoir", "other", "solar", "wind_onshore"],
    "NO-NO1": ["biomass", "fossil_gas", "hydro_run_of_river_and_poundage", "hydro_water_reservoir", "other",
               "solar", "waste", "wind_onshore"],
    "FI": ["biomass", "energy_storage", "fossil_gas", "fossil_hard_coal", "fossil_oil", "fossil_peat",
           "hydro_run_of_river_and_poundage", "nuclear", "other", "other_renewable", "solar",
           "undeclared_psrtype", "waste", "wind_onshore"],
    "DE-LU": ["biomass", "fossil_brown_coal_lignite", "fossil_coal_derived_gas", "fossil_gas", "fossil_hard_coal",
              "fossil_oil", "geothermal", "hydro_pumped_storage", "hydro_run_of_river_and_poundage",
              "hydro_water_reservoir", "nuclear", "other", "other_renewable", "solar", "waste", "wind_offshore",
              "wind_onshore"],
    "PL": ["biomass", "energy_storage", "fossil_brown_coal_lignite", "fossil_coal_derived_gas", "fossil_gas",
           "fossil_hard_coal", "fossil_oil", "hydro_pumped_storage", "hydro_run_of_river_and_poundage",
           "hydro_water_reservoir", "other", "other_renewable", "solar", "wind_offshore", "wind_onshore"],
}


def test_every_router_zone_has_a_factor_for_every_fuel_it_reports():
    assert sorted(FUELS_SEEN) == sorted(ROUTER_ZONES)
    for zone, fuels in FUELS_SEEN.items():
        factors = load_emission_factors(zone)
        assert factors.index.is_unique
        assert set(fuels) <= set(factors.index), zone


def test_emission_factors_of_the_new_zones():
    # Sweden reports its biomass as `other`. Electricity Maps has the value 258 for each Swedish zone.
    for zone in ("SE-SE1", "SE-SE2", "SE-SE3", "SE-SE4"):
        factors = load_emission_factors(zone)
        assert factors.at["other", "g_co2e_kwh"] == 258
        assert factors.at["other", "basis"] == "electricity_maps"
    # The other zones keep the default value. The new rows do not change it.
    for zone in (None, "NO-NO1", "FI", "DE-LU", "PL"):
        assert load_emission_factors(zone).at["other", "g_co2e_kwh"] == 700
    everywhere = load_emission_factors()
    assert everywhere.at["fossil_peat", "g_co2e_kwh"] == 820   # the IPCC value for coal, as a stand-in
    assert everywhere.at["fossil_peat", "basis"] == "ipcc_proxy"
    assert everywhere.at["undeclared_psrtype", "basis"] == "assumption"
    assert set(everywhere["basis"]) <= {"ipcc", "ipcc_proxy", "assumption"}
    assert everywhere.at["fossil_hard_coal", "g_co2e_kwh"] == 820 and everywhere.at["nuclear", "g_co2e_kwh"] == 12
