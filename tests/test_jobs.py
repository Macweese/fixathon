"""Tests for src/jobs.py. They use small hand-made tables and no network."""

import tarfile

import numpy as np
import pandas as pd
import pytest

from src import contracts as c
from src import jobs as j

# Second 0 of the trace is Thursday 1970-01-01 08:00 in Asia/Shanghai.
# So Monday 1970-01-05 00:00 in Shanghai is second 316800.
MONDAY_S = 316_800
MONDAY = pd.Timestamp("1970-01-05")
HOUR = 3600
DAY = 86_400


# --- Small tables ---------------------------------------------------------------------------------

def task_row(job, task, inst_num, plan_gpu, gpu_type, start=1000.0, end=8200.0):
    return {"job_name": job, "task_name": task, "inst_num": inst_num, "status": "Terminated",
            "start_time": start, "end_time": end, "plan_cpu": 600.0, "plan_mem": 10.0,
            "plan_gpu": plan_gpu, "gpu_type": gpu_type}


def job_row(job, user="u1", status="Terminated", start=900.0, end=8200.0):
    return {"job_name": job, "inst_id": "x", "user": user, "status": status, "start_time": start, "end_time": end}


TASKS = pd.DataFrame([
    task_row("quarter", "worker", 1.0, 25.0, "T4"),                 # 0.25 GPU -> counts as 1
    task_row("two", "worker", 2.0, 100.0, "V100"),                  # 2 GPUs
    task_row("two", "ps", 1.0, np.nan, None),                       # a task with no GPU: ignored
    task_row("one_and_half", "worker", 3.0, 50.0, "P100"),          # 1.5 GPUs -> 2 cards
    task_row("ten_tenths", "worker", 10.0, 10.0, "T4"),             # exactly 1 GPU, must not become 2
    task_row("five_quarters", "worker", 5.0, 25.0, "T4"),           # 1.25 GPUs -> 2 cards (round up)
    task_row("cpu_only", "worker", 4.0, np.nan, None),              # no GPU at all: not a GPU job
    task_row("mixed", "a", 1.0, 100.0, "T4", start=1000.0, end=2000.0),
    task_row("mixed", "b", 1.0, 100.0, "V100", start=3000.0, end=9000.0),
])
JOB_NAMES = ["quarter", "two", "one_and_half", "ten_tenths", "five_quarters", "cpu_only", "mixed"]
JOBS = pd.DataFrame([job_row(name) for name in JOB_NAMES])

SPECS = pd.DataFrame({
    "card_type": ["H100", "OLD", "V100", "PLAIN"],
    "active_kw": [0.7, 0.25, 0.3, 0.1],
    "idle_kw": [0.07, 0.025, 0.03, 0.01],
    "mem_gb": [80.0, 16.0, 32.0, 8.0],
    "speed_training": [1.0, 0.25, 0.5, 0.2],
    "speed_inference": [1.0, 0.25, 0.1, 0.2],
    "precisions": ["fp32 fp16 bf16", "fp32 fp16", "fp32 fp16", "fp32"],
    "embodied_kg": [164.0, 130.0, 130.0, 100.0],
    "source": "test",
    "is_mock": True,
})[c.GPU_SPEC_COLUMNS]


def make_fleet(cards_at_site):
    """A fleet table with the given number of cards at each site. Only `site` matters here."""
    site = np.repeat(list(cards_at_site), list(cards_at_site.values()))
    fleet = pd.DataFrame({"card": [f"card{i}" for i in range(len(site))], "server": "s", "site": site,
                          "zone": "SE-SE3", "card_type": "H100", "n_gpus": 8, "host_idle_kw": 0.8,
                          "host_active_kw": 1.5, "age_flh": 0.0, "value_eur": 1.0, "is_mock": True})
    return fleet[c.FLEET_COLUMNS]


FLEET = make_fleet({"north": 30, "south": 10})


def make_trace(n, n_users=5, card="OLD", hours=2.0, mem=4.0):
    """A trace week with n jobs. Job i belongs to user i % n_users."""
    return pd.DataFrame({
        "job": [f"job{i}" for i in range(n)],
        "user": [f"user{i % n_users}" for i in range(n)],
        "submit_ts": c.DEMO_START + pd.to_timedelta(np.arange(n) % 600 * 15, unit="min"),
        "trace_duration_h": hours,
        "k_gpus": 1,
        "trace_gpu_type": card,
        "gpu_mem_gb": mem,
    })[j.TRACE_COLUMNS]


# --- Reading the trace ----------------------------------------------------------------------------

def test_read_table_reads_a_csv_with_no_header_from_the_tar_file(tmp_path, monkeypatch):
    csv = tmp_path / "pai_job_table.csv"
    csv.write_text("jobA,inst1,userA,Terminated,100.0,200.0\njobB,inst2,userB,Failed,300.0,\n")
    with tarfile.open(tmp_path / "pai_job_table.tar.gz", "w:gz") as tar:
        tar.add(csv, arcname="pai_job_table.csv")
    monkeypatch.setattr(j, "_CACHE", tmp_path)  # the file is in the cache, so nothing is downloaded
    table = j.read_table("pai_job_table")
    assert list(table.columns) == j.TABLE_COLUMNS["pai_job_table"]
    assert list(table["job_name"]) == ["jobA", "jobB"]
    assert table["start_time"].tolist() == [100.0, 300.0]
    assert np.isnan(table["end_time"][1])


def test_gpu_jobs_counts_the_gpus_of_the_whole_job():
    jobs = j.gpu_jobs(JOBS, TASKS).set_index("job")
    assert "cpu_only" not in jobs.index
    assert jobs["gpu_share"].to_dict() == {"quarter": 0.25, "two": 2.0, "one_and_half": 1.5, "ten_tenths": 1.0,
                                           "five_quarters": 1.25, "mixed": 2.0}
    assert jobs["k_gpus"].to_dict() == {"quarter": 1, "two": 2, "one_and_half": 2, "ten_tenths": 1,
                                        "five_quarters": 2, "mixed": 2}


def test_gpu_jobs_reads_type_duration_and_submit_time():
    jobs = j.gpu_jobs(JOBS, TASKS).set_index("job")
    assert jobs.loc["two", "trace_gpu_type"] == "V100"
    assert pd.isna(jobs.loc["mixed", "trace_gpu_type"])  # two card types in one job: unknown
    assert jobs.loc["two", "trace_duration_h"] == pytest.approx(2.0)   # 1000 s to 8200 s
    assert jobs.loc["mixed", "trace_duration_h"] == pytest.approx(8000 / 3600)  # first start to last end
    assert jobs.loc["two", "submit_s"] == 900.0  # the time in the job table, not the start of the task
    assert jobs.loc["two", "user"] == "u1"


def test_filter_jobs_drops_the_right_jobs_and_counts_them():
    def row(job, status="Terminated", hours=2.0, k=1, card="T4"):
        return {"job": job, "status": status, "trace_duration_h": hours, "k_gpus": k, "trace_gpu_type": card}

    jobs = pd.DataFrame([
        row("good"),
        row("failed", status="Failed"),
        row("running", status="Running", hours=np.nan),
        row("short", hours=0.24),
        row("just_15_minutes", hours=0.25),
        row("long", hours=24.01),
        row("just_24_hours", hours=24.0),
        row("big", k=9),
        row("just_8_gpus", k=8),
        row("misc", card="MISC"),
        row("no_type", card=None),
        row("failed_and_short", status="Failed", hours=0.1),  # counted once, at the first filter
    ])
    kept, dropped = j.filter_jobs(jobs)
    assert sorted(kept["job"]) == ["good", "just_15_minutes", "just_24_hours", "just_8_gpus"]
    assert dropped == {"did not end normally": 3, "shorter than 15 minutes": 1, "longer than 24 hours": 1,
                       "more than 8 GPUs": 1, "unknown GPU type": 2}
    assert len(kept) + sum(dropped.values()) == len(jobs)


def test_local_time_keeps_the_weekday_of_the_trace():
    local = j.local_time(pd.Series([0.0, MONDAY_S]))
    assert local[0] == pd.Timestamp("1970-01-01 08:00")  # second 0 is 08:00 in Shanghai
    assert local[1] == MONDAY and local[1].day_name() == "Monday"


def test_move_to_demo_week_keeps_weekday_and_time_of_day():
    jobs = pd.DataFrame({
        "job": ["before", "monday", "wednesday", "sunday_night", "after"],
        "submit_s": [MONDAY_S - 1,                              # one second before the week
                     MONDAY_S + 9 * HOUR + 7 * 60,              # Monday 09:07
                     MONDAY_S + 2 * DAY + 14 * HOUR + 44 * 60 + 59,  # Wednesday 14:44:59
                     MONDAY_S + 7 * DAY - 1,                    # Sunday 23:59:59
                     MONDAY_S + 7 * DAY],                       # the next Monday
    })
    week = j.move_to_demo_week(jobs, MONDAY).set_index("job")
    assert list(week.index) == ["monday", "wednesday", "sunday_night"]
    assert week.loc["monday", "submit_ts"] == pd.Timestamp("2026-11-23 09:00", tz="UTC")
    assert week.loc["wednesday", "submit_ts"] == pd.Timestamp("2026-11-25 14:30", tz="UTC")
    assert week.loc["sunday_night", "submit_ts"] == pd.Timestamp("2026-11-29 23:45", tz="UTC")
    assert list(week["submit_ts"].dt.day_name()) == ["Monday", "Wednesday", "Sunday"]
    assert (week["submit_ts"] >= c.DEMO_START).all() and (week["submit_ts"] < c.DEMO_END).all()


def test_pick_week_takes_the_week_with_the_median_load():
    # The trace starts late on a Monday and ends on a Sunday. Those two days are not full days,
    # so their weeks (with 80 GPU hours each) are no candidates.
    # The three full weeks between them have 10, 30 and 20 GPU hours. The median week is the last.
    jobs = pd.DataFrame({
        "submit_s": [MONDAY_S + 23 * HOUR,            # Monday: the first day of the trace
                     MONDAY_S + 8 * DAY + HOUR,       # week 2
                     MONDAY_S + 15 * DAY + HOUR,      # week 3
                     MONDAY_S + 16 * DAY + HOUR,      # week 3
                     MONDAY_S + 27 * DAY + HOUR,      # week 4, on its Sunday
                     MONDAY_S + 34 * DAY + HOUR],     # Sunday of week 5: the last day of the trace
        "k_gpus": [8, 2, 2, 5, 4, 8],
        "trace_duration_h": [10.0, 5.0, 10.0, 2.0, 5.0, 10.0],
    })
    load = j.week_loads(jobs)
    assert list(load.index) == [MONDAY + pd.Timedelta(days=days) for days in (7, 14, 21)]
    assert load.tolist() == [10.0, 30.0, 20.0]
    assert j.pick_week(jobs) == MONDAY + pd.Timedelta(days=21)


def test_pick_week_takes_the_lower_middle_week_if_the_number_of_weeks_is_even():
    # Four full weeks with 10, 30, 20 and 40 GPU hours. The middle weeks have 20 and 30: we take 20.
    days = [0, 8, 15, 22, 29, 41]  # the first day, one job in each full week, the last day
    jobs = pd.DataFrame({"submit_s": [MONDAY_S + day * DAY + 23 * HOUR for day in days],
                         "k_gpus": 1, "trace_duration_h": [5.0, 10.0, 30.0, 20.0, 40.0, 5.0]})
    assert j.week_loads(jobs).tolist() == [10.0, 30.0, 20.0, 40.0]
    assert j.pick_week(jobs) == MONDAY + pd.Timedelta(days=21)


def test_measured_gpu_memory_is_the_memory_on_one_card():
    tasks = pd.DataFrame([
        task_row("share", "w", 1.0, 25.0, "T4"),        # one instance on a quarter of a card
        task_row("packed", "w", 8.0, 25.0, "T4"),       # 8 instances on 2 cards: 4 on each card
        task_row("wide", "w", 1.0, 400.0, "V100"),      # one instance on 4 cards
        task_row("two_tasks", "a", 1.0, 100.0, "T4"),   # a large and a small instance, one card each
        task_row("two_tasks", "b", 1.0, 100.0, "T4"),
        task_row("no_sensor", "w", 1.0, 100.0, "T4"),
        task_row("half_sensor", "a", 1.0, 100.0, "T4"),
        task_row("half_sensor", "b", 1.0, 100.0, "T4"),
    ])
    sensors = pd.DataFrame(
        [("share", "w", 0.5), ("packed", "w", 1.0), ("packed", "w", 0.8), ("packed", "w", 0.2),  # 3 of 8 instances
         ("wide", "w", 40.0), ("two_tasks", "a", 10.0), ("two_tasks", "b", 2.0), ("half_sensor", "a", 3.0)],
        columns=["job_name", "task_name", "max_gpu_wrk_mem"])
    jobs = pd.DataFrame({"job": ["share", "packed", "wide", "two_tasks", "no_sensor", "half_sensor"],
                         "gpu_share": [0.25, 2.0, 4.0, 2.0, 1.0, 2.0]})
    memory = j.measured_gpu_memory(sensors, tasks, jobs)
    assert memory.to_dict() == pytest.approx({
        "share": 0.5,       # alone on its card
        "packed": 4.0,      # 8 instances x 1.0 GB (the largest measured) / 2 cards
        "wide": 10.0,       # 40 GB over 4 cards
        "two_tasks": 10.0,  # the card of the large instance needs 10 GB, not the mean of 6 GB
    })
    assert "no_sensor" not in memory.index and "half_sensor" not in memory.index


# --- The job table --------------------------------------------------------------------------------

def test_to_jobs_has_the_columns_of_the_contract_and_real_rows():
    jobs = j.to_jobs(make_trace(40), SPECS, FLEET)
    assert list(jobs.columns) == c.JOB_COLUMNS + ["trace_duration_h", "trace_gpu_type"]
    c.check_columns(jobs, c.JOB_COLUMNS, "job table")
    assert len(jobs) == 40 and jobs["job"].is_unique
    assert not jobs["is_mock"].any()
    assert not jobs.isna().any().any()
    assert set(jobs["job_class"]) <= set(c.JOB_CLASSES)
    assert jobs["k_gpus"].dtype.kind == "i"


def test_a_2_hour_job_on_a_card_with_speed_a_quarter_is_half_an_h100_hour():
    jobs = j.to_jobs(make_trace(40, card="OLD", hours=2.0), SPECS, FLEET)  # OLD: both speeds are 0.25
    assert jobs["work_h100_h"].tolist() == pytest.approx([0.5] * 40)
    reference = j.to_jobs(make_trace(40, card="H100", hours=2.0), SPECS, FLEET)
    assert reference["work_h100_h"].tolist() == pytest.approx([2.0] * 40)


def test_work_uses_the_speed_column_of_the_job_class():
    jobs = j.to_jobs(make_trace(200, card="V100", hours=3.0), SPECS, FLEET)  # V100: training 0.5, inference 0.1
    is_training = jobs["job_class"].isin(["training", "fine_tuning"])
    assert is_training.any() and (~is_training).any()
    assert jobs.loc[is_training, "work_h100_h"].tolist() == pytest.approx([1.5] * int(is_training.sum()))
    assert jobs.loc[~is_training, "work_h100_h"].tolist() == pytest.approx([0.3] * int((~is_training).sum()))


def test_to_jobs_stops_if_the_spec_table_has_no_row_for_a_trace_card():
    with pytest.raises(ValueError, match="K80"):
        j.to_jobs(make_trace(3, card="K80"), SPECS, FLEET)


def test_v100m32_uses_the_v100_row_of_the_spec_table():
    jobs = j.to_jobs(make_trace(200, card="V100M32", hours=2.0, mem=np.nan), SPECS, FLEET)
    assert set(jobs["trace_gpu_type"]) == {"V100"}
    assert set(jobs["mem_gb"]) == {32.0}
    assert set(jobs["work_h100_h"].round(9)) == {1.0, 0.2}  # 2 h x 0.5 (training) or 2 h x 0.1 (inference)


def test_memory_is_the_measured_value_or_the_card_memory():
    trace = make_trace(3, card="OLD")  # OLD has 16 GB
    trace["gpu_mem_gb"] = [4.5, np.nan, 20.0]
    jobs = j.to_jobs(trace, SPECS, FLEET)
    assert jobs["mem_gb"].tolist() == [4.5, 16.0, 16.0]  # measured, no measurement, cut to the card


def test_deadlines_follow_the_rule_of_the_design():
    job_class = pd.Series(["training", "training", "fine_tuning", "batch_inference", "online_inference"])
    submit = pd.Series([c.DEMO_START] * 5)
    hours = pd.Series([2.0, 10.0, 7.0, 10.0, 2.0])
    waits = j.deadlines(job_class, submit, hours) - submit
    assert waits.tolist() == [pd.Timedelta(hours=h) for h in (24, 40, 28, 24, 3)]
    with pytest.raises(ValueError):
        j.deadlines(pd.Series(["gaming"]), submit[:1], hours[:1])


def test_deadlines_in_the_job_table_agree_with_the_contract():
    trace = make_trace(300)
    trace["trace_duration_h"] = np.random.default_rng(1).integers(900, 86_400, 300) / 3600  # whole seconds
    jobs = j.to_jobs(trace, SPECS, FLEET)
    assert set(jobs["job_class"]) == set(c.JOB_CLASSES)
    expected = [c.deadline_for(k, s, h) for k, s, h in zip(jobs["job_class"], jobs["submit_ts"], jobs["trace_duration_h"])]
    difference = (jobs["deadline_ts"] - pd.Series(expected)).abs()
    assert difference.max() < pd.Timedelta(microseconds=1)  # float rounding only
    assert (jobs["deadline_ts"] > jobs["submit_ts"]).all()


def test_each_user_has_one_home_site_and_one_stay_local_value():
    trace = make_trace(400, n_users=20)
    jobs = j.to_jobs(trace, SPECS, FLEET)
    per_user = jobs.assign(user=trace["user"]).groupby("user").agg(sites=("home_site", "nunique"), local=("stay_local", "nunique"))
    assert (per_user["sites"] == 1).all() and (per_user["local"] == 1).all()
    assert set(jobs["home_site"]) == {"north", "south"}


def test_home_sites_follow_the_number_of_cards_and_stay_local_is_about_ten_percent():
    trace = make_trace(4000, n_users=4000)  # one job per user
    jobs = j.to_jobs(trace, SPECS, FLEET)   # north has 30 of the 40 cards
    assert (jobs["home_site"] == "north").mean() == pytest.approx(0.75, abs=0.03)
    assert jobs["stay_local"].mean() == pytest.approx(j.STAY_LOCAL_SHARE, abs=0.02)
    shares = jobs["job_class"].value_counts(normalize=True)
    for job_class, share in j.CLASS_SHARES.items():
        assert shares[job_class] == pytest.approx(share, abs=0.03)


def test_memory_is_cut_at_the_real_trace_card_and_not_at_the_spec_row():
    # The spec table has ONE V100 row with 32 GB. But the trace type "V100" is the 16 GB card.
    # So a V100 job can need at most 16 GB. Only a V100M32 job can need up to 32 GB.
    assert SPECS.set_index("card_type").loc["V100", "mem_gb"] == 32.0
    trace = make_trace(5)
    trace["trace_gpu_type"] = ["V100", "V100M32", "V100", "V100M32", "V100"]
    trace["gpu_mem_gb"] = [41.6, 41.6, np.nan, 10.4, 17.4]
    jobs = j.to_jobs(trace, SPECS, FLEET)
    assert jobs["mem_gb"].tolist() == [16.0, 32.0, 16.0, 10.4, 16.0]
    assert set(jobs["trace_gpu_type"]) == {"V100"}  # both types still use the V100 row for the speed


def test_every_known_trace_card_has_a_real_memory():
    assert set(j.TRACE_CARD_MEM_GB) == set(j.KNOWN_GPU_TYPES)
    assert j.TRACE_CARD_MEM_GB["V100"] == 16.0 and j.TRACE_CARD_MEM_GB["V100M32"] == 32.0


def test_main_does_not_write_the_job_table(tmp_path, monkeypatch, capsys):
    # data/jobs.parquet has ONE writer: the scheduler. It sets the final home sites.
    # If src.jobs wrote the file too, it would no longer fit to the placements.
    written = []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **kwargs: written.append(str(path)))
    monkeypatch.setattr(j, "read_trace_week", lambda rebuild=False: make_trace(40))
    monkeypatch.setattr(j, "load_gpu_specs", lambda: SPECS)
    monkeypatch.setattr(j, "load_fleet", lambda: FLEET)
    for name in ("GPU_SPECS_PATH", "FLEET_PATH"):
        path = tmp_path / f"{name}.csv"
        path.write_text("here")
        monkeypatch.setattr(j, name, path)
    monkeypatch.setattr(j, "JOBS_PATH", tmp_path / "jobs.parquet")
    j.main()
    assert written == []  # the trace week is faked here, so main() must save nothing at all
    assert not (tmp_path / "jobs.parquet").exists()
    output = capsys.readouterr().out
    assert "NOT written" in output and "src.schedule" in output
    assert "40 jobs" in output  # the summary is still printed


def test_a_job_can_run_on_the_card_type_of_the_trace():
    for card in ["OLD", "PLAIN", "H100"]:
        jobs = j.to_jobs(make_trace(300, card=card), SPECS, FLEET)
        allowed = SPECS.set_index("card_type").loc[card, "precisions"]
        assert all(c.supports_precision(allowed, precision) for precision in jobs["precision"])
        assert set(jobs["precision"]) == set(allowed.split())  # every format that the card has is used
    assert set(j.PRECISION_SHARES) <= {"fp32", "fp16", "bf16"}


def test_to_jobs_gives_the_same_result_for_the_same_seed_and_any_row_order():
    trace = make_trace(200, n_users=30)
    first = j.to_jobs(trace, SPECS, FLEET, seed=0)
    pd.testing.assert_frame_equal(first, j.to_jobs(trace, SPECS, FLEET, seed=0))
    shuffled = j.to_jobs(trace.sample(frac=1, random_state=3), SPECS, FLEET, seed=0)
    pd.testing.assert_frame_equal(first.sort_values("job").reset_index(drop=True),
                                  shuffled.sort_values("job").reset_index(drop=True))
    other = j.to_jobs(trace, SPECS, FLEET, seed=1)
    assert (first["job_class"] != other["job_class"]).any()


def test_shares_at_the_top_of_the_file_are_valid():
    assert set(j.CLASS_SHARES) == set(c.JOB_CLASSES)
    assert sum(j.CLASS_SHARES.values()) == pytest.approx(1.0)
    assert sum(j.PRECISION_SHARES.values()) == pytest.approx(1.0)
    assert j.pick(np.array([0.0, 0.39, 0.41, 0.95, 1.0]), {"a": 0.4, "b": 0.5, "c": 0.1}).tolist() == ["a", "a", "b", "c", "c"]


# --- sample_jobs and mock_jobs --------------------------------------------------------------------

def test_sample_jobs_is_close_to_its_target():
    jobs = j.mock_jobs(500, ["north", "south"], seed=1)
    work = jobs["k_gpus"] * jobs["work_h100_h"]
    target = 0.3 * work.sum()
    sample = j.sample_jobs(jobs, target, seed=0)
    sample_work = (sample["k_gpus"] * sample["work_h100_h"]).sum()
    assert abs(sample_work - target) <= work.max() / 2 + 1e-9  # the cut is at most half a job away
    assert 0 < len(sample) < len(jobs)
    assert sample["job"].is_unique and set(sample["job"]) <= set(jobs["job"])
    assert list(sample.columns) == list(jobs.columns)
    assert sample["submit_ts"].is_monotonic_increasing


def test_sample_jobs_handles_the_ends_and_the_seed():
    jobs = j.mock_jobs(200, ["north"], seed=2)
    assert len(j.sample_jobs(jobs, 0.0)) == 0
    assert len(j.sample_jobs(jobs, 1e9)) == len(jobs)
    target = 0.5 * (jobs["k_gpus"] * jobs["work_h100_h"]).sum()
    pd.testing.assert_frame_equal(j.sample_jobs(jobs, target, seed=5), j.sample_jobs(jobs, target, seed=5))
    assert set(j.sample_jobs(jobs, target, seed=5)["job"]) != set(j.sample_jobs(jobs, target, seed=6)["job"])


def test_mock_jobs_are_marked_as_mock_and_have_the_same_columns():
    sites = pd.DataFrame({"site": ["north", "south", "east"]})
    jobs = j.mock_jobs(300, sites, seed=0)
    assert len(jobs) == 300 and jobs["is_mock"].all()
    assert list(jobs.columns) == list(j.to_jobs(make_trace(5), SPECS, FLEET).columns)
    assert set(jobs["home_site"]) == {"north", "south", "east"}
    assert set(jobs["job_class"]) <= set(c.JOB_CLASSES)
    assert set(jobs["precision"]) <= {"fp32", "fp16", "bf16"}
    assert (jobs["submit_ts"] >= c.DEMO_START).all() and (jobs["submit_ts"] < c.DEMO_END).all()
    assert (jobs["submit_ts"] == jobs["submit_ts"].dt.floor("15min")).all()
    assert jobs["k_gpus"].between(1, j.MAX_GPUS).all()
    assert jobs["trace_duration_h"].between(j.MIN_DURATION_H, j.MAX_DURATION_H).all()
    expected = [c.deadline_for(k, s, h) for k, s, h in zip(jobs["job_class"], jobs["submit_ts"], jobs["trace_duration_h"])]
    assert (jobs["deadline_ts"] - pd.Series(expected)).abs().max() < pd.Timedelta(milliseconds=1)
    pd.testing.assert_frame_equal(jobs, j.mock_jobs(300, sites, seed=0))


# --- The saved copy of the real week --------------------------------------------------------------

@pytest.mark.skipif(not j.SAVED_TRACE_WEEK_PATH.exists(), reason="saved_data/trace_week.parquet is not there")
def test_saved_trace_week_obeys_the_filters():
    week = pd.read_parquet(j.SAVED_TRACE_WEEK_PATH)
    assert list(week.columns) == j.TRACE_COLUMNS
    assert len(week) > 1000 and week["job"].is_unique
    assert (week["submit_ts"] >= c.DEMO_START).all() and (week["submit_ts"] < c.DEMO_END).all()
    assert (week["submit_ts"] == week["submit_ts"].dt.floor("15min")).all()
    assert week["trace_duration_h"].between(j.MIN_DURATION_H, j.MAX_DURATION_H).all()
    assert week["k_gpus"].between(1, j.MAX_GPUS).all()
    assert set(week["trace_gpu_type"]) <= set(j.KNOWN_GPU_TYPES)
    assert set(week["submit_ts"].dt.day_name()) == {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
    assert (week["gpu_mem_gb"].dropna() >= 0).all()


@pytest.mark.skipif(not (j.SAVED_TRACE_WEEK_PATH.exists() and c.GPU_SPECS_PATH.exists() and c.FLEET_PATH.exists()),
                    reason="saved_data/trace_week.parquet or the config tables are not there")
def test_no_job_of_the_saved_week_needs_more_memory_than_its_real_trace_card_has():
    week = pd.read_parquet(j.SAVED_TRACE_WEEK_PATH)
    jobs = j.to_jobs(week, c.load_gpu_specs(), c.load_fleet())
    assert list(jobs["job"]) == list(week["job"])  # same order, so we can compare row by row
    real_card_gb = week["trace_gpu_type"].map(j.TRACE_CARD_MEM_GB).to_numpy()
    assert (jobs["mem_gb"].to_numpy() <= real_card_gb).all()
    assert (jobs["mem_gb"] >= 0).all()  # the sensor table has jobs with 0 GB, so 0 is allowed
