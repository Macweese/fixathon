"""Tests for the shared formats of the idle-GPU router (part 2 of src/contracts.py)."""

import numpy as np
import pandas as pd
import pytest

from src import contracts as c

T0 = pd.Timestamp("2026-11-10 08:00", tz="UTC")


def test_tables_have_no_double_columns_and_mark_mock_data():
    for columns in (c.SLOT_COLUMNS, c.SITE_COLUMNS, c.FLEET_COLUMNS, c.GPU_SPEC_COLUMNS, c.JOB_COLUMNS, c.PLACEMENT_COLUMNS):
        assert len(columns) == len(set(columns))
    for columns in (c.SLOT_COLUMNS, c.SITE_COLUMNS, c.FLEET_COLUMNS, c.GPU_SPEC_COLUMNS, c.JOB_COLUMNS):
        assert "is_mock" in columns


def test_cost_parts_of_a_placement_are_all_in_the_table():
    for part in ("elec_eur", "carbon_eur", "wear_eur", "move_eur", "total_eur", "co2_kg", "energy_kwh"):
        assert part in c.PLACEMENT_COLUMNS


def test_every_job_class_has_a_speed_column_in_the_spec_table():
    assert set(c.SPEED_COLUMN) == set(c.JOB_CLASSES)
    assert set(c.SPEED_COLUMN.values()) <= set(c.GPU_SPEC_COLUMNS)


def test_zones_and_slot_length():
    assert c.SLOT_H == 0.25
    assert len(c.ROUTER_ZONES) == 8 and {"SE-SE1", "SE-SE2", "SE-SE3", "SE-SE4"} <= set(c.ROUTER_ZONES)
    assert list(c.ZONE_PLACES) == c.ROUTER_ZONES


def test_demo_week_is_inside_the_slot_table_with_room_for_late_jobs():
    assert c.SLOTS_START <= c.DEMO_START < c.DEMO_END
    assert c.SLOTS_END - c.DEMO_END >= pd.Timedelta(days=4)  # a 24 h job has a deadline 4 days after it arrives
    assert (c.SLOTS_END - c.SLOTS_START) / pd.Timedelta(minutes=c.SLOT_MINUTES) == 2880


def test_gpu_temperature_follows_the_outside_air_only_with_free_cooling():
    assert c.gpu_temp_c([-5, 8, 12, 30]).tolist() == [63, 63, 67, 72]  # inlet 18, 18, 22, 27
    assert c.gpu_temp_c([-5, 30], free_cooling=False).tolist() == [67, 67]
    assert c.has_free_cooling([1.1, 1.5, 1.0], [1.4, 1.5, 1.0]).tolist() == [True, False, False]


def test_duration_and_slots():
    assert c.duration_h(6, 0.5) == 12  # a card with half the speed needs twice the time
    assert c.slots_needed([0.25, 0.26, 2.0, 0.1]).tolist() == [1, 2, 8, 1]


def test_deadline_rule_of_the_design():
    def hours(job_class, duration):
        return (c.deadline_for(job_class, T0, duration) - T0) / pd.Timedelta(hours=1)

    assert hours("training", 2) == 24       # max(4 x 2, 24)
    assert hours("fine_tuning", 10) == 40   # max(4 x 10, 24)
    assert hours("batch_inference", 10) == 24
    assert hours("online_inference", 2) == 3  # runs now: only the 1.5 x buffer
    with pytest.raises(ValueError):
        c.deadline_for("gaming", T0, 1)


def test_deadline_check_uses_the_buffer_and_the_transfer_time():
    deadline = T0 + pd.Timedelta(hours=3)
    assert c.meets_deadline(T0, 2.0, deadline)                  # 1.5 x 2 h = 3 h: just in time
    assert not c.meets_deadline(T0 + pd.Timedelta(minutes=30), 2.0, deadline)  # a moved job starts 0.5 h later: too late
    starts = pd.DatetimeIndex([T0, T0 + pd.Timedelta(minutes=15)])
    assert np.asarray(c.meets_deadline(starts, 2.0, deadline)).tolist() == [True, False]


def test_precision():
    assert c.supports_precision("fp32 fp16 bf16", "bf16")
    assert not c.supports_precision("fp32 fp16", "bf16")


def test_carbon_price_fallback_and_conversions():
    assert c.Params().carbon_price_eur_t == 82.16
    # 1 kWh at 100 EUR/MWh and 500 g/kWh: 0.10 EUR of electricity and 0.041 EUR of carbon.
    assert 100 / c.MWH_TO_KWH == pytest.approx(0.10)
    assert 82.16 * 500 * c.G_TO_T == pytest.approx(0.04108)


def test_loaders_stop_on_a_missing_column(tmp_path):
    path = tmp_path / "jobs.parquet"
    pd.DataFrame({"job": ["a"]}).to_parquet(path)
    with pytest.raises(ValueError, match="job table"):
        c.load_jobs(path)
