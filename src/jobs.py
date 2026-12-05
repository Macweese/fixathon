"""Make the job table from one week of the Alibaba PAI 2020 GPU trace.

Run:  python -m src.jobs

Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
(Weng et al., "MLaaS in the Wild", NSDI 2022). Cite the paper when you use the data.

REAL (from the trace): which jobs there are, when they arrive, how long they run, how many GPUs
they ask for and the card type they ran on.
DERIVED (measured values of the trace + our rule): mem_gb, the GPU memory on each card. It comes
from the sensor table with the rule of measured_gpu_memory(). It is not a direct measurement.
ASSUMED (our rules, the constants below): job class, precision, home site, stay_local, deadline.

This file does NOT write data/jobs.parquet. The scheduler writes it (python -m src.schedule).
The scheduler calls to_jobs() and then sets the final home sites with the rule of src/owners.py.
So the file has one writer, and it always fits to the placements.

The three trace tables that we read:
    pai_job_table     one row per job: user, status, start_time (the time of submission)
    pai_task_table    one or more tasks per job: inst_num, plan_gpu (percent of one GPU), gpu_type
    pai_sensor_table  one row per instance: max_gpu_wrk_mem (GB of GPU memory, the maximum)
Times are in seconds. The dates are fake. The weekday and the time of day are real in the time
zone Asia/Shanghai (the README of the trace says so).

The steps:
    read_trace_week()   trace -> one week of GPU jobs, moved onto the demo week
    to_jobs()           that week -> the job table of src/contracts.py (adds our assumed columns)
    sample_jobs()       a random part of the job table with a wanted amount of work
    mock_jobs()         invented jobs for tests (is_mock = True)
"""

import hashlib
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.contracts import (
    CACHE_DIR,
    DATA_DIR,
    DEMO_END,
    DEMO_START,
    FLEET_PATH,
    GPU_SPECS_PATH,
    JOB_CLASSES,
    JOB_COLUMNS,
    JOBS_PATH,
    REFERENCE_CARD,
    SAVED_DIR,
    SLOT_MINUTES,
    SPEED_COLUMN,
    Params,
    load_fleet,
    load_gpu_specs,
)

# --- Our assumptions. Change them here, not in the code below. ---------------------------------
# ASSUMPTION: the trace has no job class. We give each job a class with these chances.
CLASS_SHARES = {"training": 0.40, "fine_tuning": 0.20, "batch_inference": 0.30, "online_inference": 0.10}
# ASSUMPTION: the trace has no number format. We give each job a format with these chances.
# A job only gets a format that the card type of the trace supports (see pick_precision).
PRECISION_SHARES = {"fp32": 0.50, "fp16": 0.30, "bf16": 0.20}
# ASSUMPTION: the data of this share of the users cannot leave their home site.
STAY_LOCAL_SHARE = 0.10

# --- The filters (from the task and docs/DESIGN.md) ---------------------------------------------
MIN_DURATION_H = 0.25  # 15 minutes
MAX_DURATION_H = 24.0
MAX_GPUS = 8           # a job must fit in ONE server
# The card types of the trace that are one real card, and the row of the GPU spec table for each.
# "V100M32" is the V100 with 32 GB of memory. The spec table has one V100 row: the chip is the same,
# so the speed is the same.
# The trace also has "MISC": a mix of old cards (the README names K40m, K80 and M60). We do not
# know which card a MISC job used, so we do not know its speed. We count MISC as an unknown GPU
# type and drop those jobs.
SPEC_CARD_OF_TRACE_TYPE = {"T4": "T4", "P100": "P100", "V100": "V100", "V100M32": "V100"}
KNOWN_GPU_TYPES = list(SPEC_CARD_OF_TRACE_TYPE)
# The memory of the real card of each trace type, in GB. A job cannot need more on one card.
# Source: the NVIDIA data sheets of the T4, P100 and V100. The README of the trace does not give
# the memory. "V100" is the V100 with 16 GB and "V100M32" the one with 32 GB.
# ASSUMPTION: the P100 is the 16 GB card (NVIDIA also made one with 12 GB).
# Checked on the trace week: a job on ONE card used at most 15.6 GB (T4), 15.9 GB (P100),
# 15.5 GB (V100) and 30.1 GB (V100M32). That fits to these numbers.
TRACE_CARD_MEM_GB = {"T4": 16.0, "P100": 16.0, "V100": 16.0, "V100M32": 32.0}

# --- The trace files ----------------------------------------------------------------------------
SOURCE = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/"
TRACE_TIMEZONE = "Asia/Shanghai"
MAX_DOWNLOAD_BYTES = 1_500_000_000  # we skip a file that is larger than this
_CACHE = CACHE_DIR / "alibaba"
# The CSV files have no header line. These are the column names from the .header files of the trace.
TABLE_COLUMNS = {
    "pai_job_table": ["job_name", "inst_id", "user", "status", "start_time", "end_time"],
    "pai_task_table": ["job_name", "task_name", "inst_num", "status", "start_time", "end_time",
                       "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"],
    "pai_sensor_table": ["job_name", "task_name", "worker_name", "inst_id", "machine", "gpu_name",
                         "cpu_usage", "gpu_wrk_util", "avg_mem", "max_mem", "avg_gpu_wrk_mem",
                         "max_gpu_wrk_mem", "read", "write", "read_count", "write_count"],
    "pai_machine_spec": ["machine", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu"],
}
# The SHA-256 of each file, from the README of the trace. A download with another value is refused.
SHA256 = {
    "pai_job_table": "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0",
    "pai_task_table": "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5",
    "pai_sensor_table": "9a0b82e8bdf3949281e4ba1423d9b4b34847e52799eecb138966de46da69c7a0",
    "pai_machine_spec": "cc0d38a4045af1b1af8179de8b1b54b1ddd995e6160d6d061a6b1000f1276c2d",
}

# --- Our tables ---------------------------------------------------------------------------------
# trace_week: one row per trace job. gpu_mem_gb is empty (NaN) if the trace has no measurement.
# gpu_mem_gb is DERIVED with the rule of measured_gpu_memory(). It can be above the memory of the
# card (the rule can put too many instances on one card). to_jobs() cuts it at TRACE_CARD_MEM_GB.
TRACE_COLUMNS = ["job", "user", "submit_ts", "trace_duration_h", "k_gpus", "trace_gpu_type", "gpu_mem_gb"]
TRACE_WEEK_PATH = DATA_DIR / "trace_week.parquet"
SAVED_TRACE_WEEK_PATH = SAVED_DIR / "trace_week.parquet"
MAX_SAVED_BYTES = 5_000_000  # we only put the week in saved_data/ (in Git) if it is smaller
# The job table has the columns of the contract and these two, so that a reader can check the work.
JOB_TABLE_COLUMNS = JOB_COLUMNS + ["trace_duration_h", "trace_gpu_type"]
WEEK = DEMO_END - DEMO_START
SLOT = f"{SLOT_MINUTES}min"


# =============================================================================================
# Part 1: read the trace
# =============================================================================================

def download(table: str) -> Path:
    """Download one table of the trace to data/cache/alibaba/. Use the saved file if we have it."""
    path = _CACHE / f"{table}.tar.gz"
    if path.exists():
        return path
    url = f"{SOURCE}{table}.tar.gz"
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    if size > MAX_DOWNLOAD_BYTES:
        raise RuntimeError(f"{table} has {size / 1e9:.1f} GB. That is too large, so we do not download it.")
    _CACHE.mkdir(parents=True, exist_ok=True)
    part = _CACHE / f"{table}.tar.gz.part"
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=120) as response, open(part, "wb") as file:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1 << 20):
            file.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != SHA256[table]:
        part.unlink()
        raise RuntimeError(f"The download of {table} does not have the SHA-256 value of the trace README.")
    part.rename(path)
    return path


def read_table(table: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read one table of the trace. We read the CSV inside the .tar.gz file and unpack nothing to disk."""
    with tarfile.open(download(table)) as tar:
        return pd.read_csv(tar.extractfile(f"{table}.csv"), header=None, names=TABLE_COLUMNS[table], usecols=columns)


def gpu_jobs(job_table: pd.DataFrame, task_table: pd.DataFrame) -> pd.DataFrame:
    """Join the job table and the task table: one row for each job that asked for a GPU.

    gpu_share         GPUs of the whole job = sum over its tasks of plan_gpu / 100 x inst_num
    k_gpus            gpu_share rounded up. A share below one GPU counts as 1 card.
    trace_gpu_type    card type of its GPU tasks. Empty if the trace has no type or more than one.
    trace_duration_h  hours from the start of its first GPU task to the end of its last GPU task
    submit_s          second of the trace in which the user sent the job (start_time of the job table)
    """
    tasks = task_table[task_table["plan_gpu"] > 0]
    tasks = tasks.assign(gpu_percent=tasks["plan_gpu"] * tasks["inst_num"])
    per_job = tasks.groupby("job_name").agg(
        gpu_percent=("gpu_percent", "sum"),
        n_types=("gpu_type", "nunique"),
        trace_gpu_type=("gpu_type", "first"),
        first_start=("start_time", "min"),
        last_end=("end_time", "max"),
    )
    jobs = job_table[["job_name", "user", "status", "start_time"]].merge(per_job, left_on="job_name", right_index=True)
    return pd.DataFrame({
        "job": jobs["job_name"],
        "user": jobs["user"],
        "status": jobs["status"],
        "submit_s": jobs["start_time"],
        "trace_duration_h": (jobs["last_end"] - jobs["first_start"]) / 3600,
        "gpu_share": jobs["gpu_percent"] / 100,
        # plan_gpu and inst_num are whole numbers, so the sum in percent is exact and ceil is safe.
        "k_gpus": np.maximum(1, np.ceil(jobs["gpu_percent"] / 100)).astype(int),
        "trace_gpu_type": jobs["trace_gpu_type"].where(jobs["n_types"] == 1),
    }).reset_index(drop=True)


def filter_jobs(jobs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep the jobs that the router can use. Return them, and how many jobs each filter drops.

    The filters run in this order. A job is counted at the first filter that drops it.
    """
    filters = {
        "did not end normally": jobs["status"] == "Terminated",
        "shorter than 15 minutes": jobs["trace_duration_h"] >= MIN_DURATION_H,
        "longer than 24 hours": jobs["trace_duration_h"] <= MAX_DURATION_H,
        f"more than {MAX_GPUS} GPUs": jobs["k_gpus"] <= MAX_GPUS,
        "unknown GPU type": jobs["trace_gpu_type"].isin(KNOWN_GPU_TYPES),
    }
    keep = pd.Series(True, index=jobs.index)
    dropped = {}
    for name, passes in filters.items():
        dropped[name] = int((keep & ~passes).sum())
        keep &= passes
    return jobs[keep], dropped


def local_time(seconds: pd.Series) -> pd.Series:
    """Trace seconds -> clock time in Asia/Shanghai. Only the weekday and the time of day are real."""
    return pd.to_datetime(seconds, unit="s", utc=True).dt.tz_convert(TRACE_TIMEZONE).dt.tz_localize(None)


def week_loads(jobs: pd.DataFrame) -> pd.Series:
    """Return the GPU hours of each candidate week of the trace, indexed by its first day.

    A candidate is 7 full days in a row that start on the weekday of DEMO_START (a Monday).
    The first and the last day of the trace are not full days, so no candidate has them.
    GPU hours of a week = sum of k_gpus x trace_duration_h of the jobs that arrive in it.
    """
    day = local_time(jobs["submit_s"]).dt.floor("D")
    gpu_hours = (jobs["k_gpus"] * jobs["trace_duration_h"]).groupby(day).sum()
    full_days = pd.date_range(day.min(), day.max(), freq="D")[1:-1]
    gpu_hours = gpu_hours.reindex(full_days, fill_value=0.0)
    days_in_week = WEEK.days
    load = gpu_hours.rolling(days_in_week).sum().shift(-(days_in_week - 1)).dropna()  # the days from this day on
    return load[load.index.weekday == DEMO_START.weekday()]


def pick_week(jobs: pd.DataFrame) -> pd.Timestamp:
    """Return the first day of the trace week with a normal load: the week with the median GPU hours.

    We sort the weeks by load and take the middle one. If the number of weeks is even, there are
    two middle weeks: we take the one with the lower load.
    """
    load = week_loads(jobs)
    if load.empty:
        raise ValueError("The trace has no full week that starts on the weekday of DEMO_START.")
    return load.sort_values(kind="stable").index[(len(load) - 1) // 2]


def move_to_demo_week(jobs: pd.DataFrame, week_start: pd.Timestamp) -> pd.DataFrame:
    """Keep the jobs that arrive in the 7 days from `week_start` and move them onto the demo week.

    The weekday and the time of day stay the same. ASSUMPTION: the clock time in Asia/Shanghai
    becomes the same clock time in UTC. Then submit_ts is moved down to the 15-minute grid.
    """
    local = local_time(jobs["submit_s"])
    in_week = (local >= week_start) & (local < week_start + WEEK)
    week = jobs[in_week].copy()
    week["submit_ts"] = (DEMO_START + (local[in_week] - week_start)).dt.floor(SLOT)
    return week


def measured_gpu_memory(sensors: pd.DataFrame, task_table: pd.DataFrame, jobs: pd.DataFrame) -> pd.Series:
    """Return the GPU memory that each job needs on one card, in GB. Indexed by job.

    DERIVED, not measured: the trace measures the memory of an instance, not of a card. We turn
    it into "memory on one card" with the rule below. Rule 1 can give more than a real card has
    (10 instances of 10.4 GB on 2.5 GPUs give 41.6 GB). to_jobs() cuts such a value at the card.

    The sensor table has the largest GPU memory of each instance, summed over the GPUs of the instance.
    The job table wants the memory on ONE card. Our rule (the larger of two numbers):
      1. Spread all instances of the job over its cards: memory of all instances / GPUs of the job.
         We take every instance of a task to be as large as the largest instance that was measured,
         because the sensor table does not have every instance.
      2. One card must hold the largest instance: its memory / its number of GPUs.
    A job is not in the result if one of its GPU tasks has no sensor row. Its gpu_mem_gb stays empty.
    """
    tasks = task_table[(task_table["plan_gpu"] > 0) & task_table["job_name"].isin(jobs["job"])]
    largest = sensors.groupby(["job_name", "task_name"])["max_gpu_wrk_mem"].max().rename("instance_gb")
    tasks = tasks.merge(largest, left_on=["job_name", "task_name"], right_index=True, how="left")
    gpus_of_instance = np.maximum(1, tasks["plan_gpu"] / 100)
    tasks = tasks.assign(
        task_gb=tasks["instance_gb"] * tasks["inst_num"],
        card_gb=tasks["instance_gb"] / gpus_of_instance,
        measured=tasks["instance_gb"].notna(),
    )
    per_job = tasks.groupby("job_name").agg(
        job_gb=("task_gb", "sum"), card_gb=("card_gb", "max"), measured=("measured", "all")
    )
    gpus_of_job = np.maximum(1, jobs.set_index("job")["gpu_share"]).reindex(per_job.index)
    memory = np.maximum(per_job["job_gb"] / gpus_of_job, per_job["card_gb"])
    return memory[per_job["measured"]].rename("gpu_mem_gb")


def build_trace_week(verbose: bool = True) -> pd.DataFrame:
    """Read the trace (download it the first time), pick the week and save data/trace_week.parquet."""
    say = print if verbose else (lambda *args: None)
    job_table = read_table("pai_job_table")
    task_table = read_table("pai_task_table")
    jobs = gpu_jobs(job_table, task_table)
    say(f"Trace: {len(job_table)} jobs, {len(jobs)} of them asked for a GPU.")
    say("GPU type of the GPU tasks:", task_table.loc[task_table["plan_gpu"] > 0, "gpu_type"].value_counts(dropna=False).to_dict())

    kept, dropped = filter_jobs(jobs)
    for name, count in dropped.items():
        say(f"  dropped, {name}: {count}")
    say(f"  kept: {len(kept)} jobs. {int((kept['gpu_share'] < 1).sum())} of them asked for less than one GPU and count as 1.")

    load = week_loads(kept)
    week_start = pick_week(kept)
    say("GPU hours of each full week of the trace (first day, fake date):")
    say(load.round(0).to_string())
    last_day = week_start + WEEK - pd.Timedelta(days=1)
    day_of_trace = int(week_start.timestamp() // 86400)  # the trace starts at second 0
    say(f"Picked the week {week_start:%Y-%m-%d} ({week_start:%A}) to {last_day:%Y-%m-%d} ({last_day:%A}): "
        f"days {day_of_trace} to {day_of_trace + WEEK.days - 1} of the trace.")

    week = move_to_demo_week(kept, week_start)
    sensors = read_table("pai_sensor_table", ["job_name", "task_name", "max_gpu_wrk_mem"])
    sensors = sensors[sensors["job_name"].isin(week["job"])]
    week["gpu_mem_gb"] = week["job"].map(measured_gpu_memory(sensors, task_table, week))
    week = week.sort_values(["submit_ts", "job"]).reset_index(drop=True)[TRACE_COLUMNS]
    say(f"Week: {len(week)} jobs, {week['user'].nunique()} users, "
        f"{(week['k_gpus'] * week['trace_duration_h']).sum():.0f} GPU hours on the cards of the trace.")
    say(f"  GPU memory from the sensor table (with our rule): {week['gpu_mem_gb'].notna().sum()} jobs. "
        f"No measurement: {week['gpu_mem_gb'].isna().sum()} jobs.")

    TRACE_WEEK_PATH.parent.mkdir(parents=True, exist_ok=True)
    week.to_parquet(TRACE_WEEK_PATH, index=False)
    say(f"Saved {TRACE_WEEK_PATH}")
    if TRACE_WEEK_PATH.stat().st_size < MAX_SAVED_BYTES:
        week.to_parquet(SAVED_TRACE_WEEK_PATH, index=False)
        say(f"Saved {SAVED_TRACE_WEEK_PATH}")
    return week


def read_trace_week(rebuild: bool = False) -> pd.DataFrame:
    """Return one week of real GPU jobs of the trace, moved onto the demo week (TRACE_COLUMNS).

    We read our saved table if there is one (data/, else saved_data/). If there is none, or if
    `rebuild` is True, we build the table from the trace files. The first build downloads 500 MB.
    """
    if not rebuild:
        for path in (TRACE_WEEK_PATH, SAVED_TRACE_WEEK_PATH):
            if path.exists():
                return pd.read_parquet(path)
    return build_trace_week()


# =============================================================================================
# Part 2: the job table
# =============================================================================================

def stable_uniform(names: pd.Series, salt: str) -> np.ndarray:
    """Turn each name into a number from 0 to 1. It looks random, but the same name always gives the same number.

    We use a hash for this. So a job keeps its class when the table is sorted or cut. `salt` makes
    the numbers of two rules (for example class and precision) different from each other.
    """
    hashed = pd.util.hash_pandas_object(salt + ":" + names.astype(str), index=False)
    return hashed.to_numpy() / 2.0**64


def pick(numbers: np.ndarray, shares: dict) -> np.ndarray:
    """Pick one key of `shares` for each number from 0 to 1. The chance of a key is its share."""
    names = np.array(list(shares))
    edges = np.cumsum(list(shares.values())) / sum(shares.values())
    return names[np.minimum(np.searchsorted(edges, numbers, side="right"), len(names) - 1)]


def pick_precision(trace: pd.DataFrame, card_precisions: pd.Series, seed: int = 0) -> pd.Series:
    """Give each job a number format that the card type of the trace supports (ASSUMPTION).

    For each card type we keep the formats of PRECISION_SHARES that the card has. The chances keep
    their ratio. So a job can always run on the card type that it ran on in the trace.
    """
    numbers = stable_uniform(trace["job"], f"{seed}:precision")
    precision = np.full(len(trace), "", dtype=object)
    for card_type in trace["trace_gpu_type"].unique():  # a loop over a few card types, not over jobs
        shares = {name: share for name, share in PRECISION_SHARES.items() if name in card_precisions[card_type].split()}
        if not shares:
            raise ValueError(f"The card type {card_type!r} supports none of {list(PRECISION_SHARES)}.")
        rows = (trace["trace_gpu_type"] == card_type).to_numpy()
        precision[rows] = pick(numbers[rows], shares)
    return pd.Series(precision.tolist(), index=trace.index)


def deadlines(job_class: pd.Series, submit_ts: pd.Series, trace_duration_h: pd.Series) -> pd.Series:
    """The rule of contracts.deadline_for for whole columns. A test checks that the two agree.

    We round the time to wait to whole milliseconds. Without this, a rounding error of the
    computer can put a deadline one nanosecond next to the right time.
    """
    is_training = job_class.isin(["training", "fine_tuning"])
    hours = np.select(
        [is_training, job_class == "batch_inference", job_class == "online_inference"],
        [np.maximum(4 * trace_duration_h, 24), 24.0, Params.runtime_buffer * trace_duration_h],
        default=np.nan,
    )
    if np.isnan(hours).any():
        raise ValueError(f"A job has an unknown class or no duration. Use one of {JOB_CLASSES}.")
    milliseconds = np.round(hours * 3_600_000).astype("int64")
    return submit_ts + pd.to_timedelta(milliseconds, unit="ms")


def home_sites(trace: pd.DataFrame, fleet: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Give each user one home site (ASSUMPTION). The chance of a site is its share of the cards.

    All jobs of a user get the same site, because the site comes from a hash of the user name.
    This plain rule does not look at the size of the jobs. So a job can need more cards than the
    largest server at its home site has. The scheduler does not keep this column: it sets the
    home sites again with the rule of src/owners.py, which looks at what fits.
    """
    cards_at_site = fleet.groupby("site").size().sort_index()
    return pick(stable_uniform(trace["user"], f"{seed}:home"), cards_at_site.to_dict())


def to_jobs(trace: pd.DataFrame, specs: pd.DataFrame, fleet: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Turn the trace week into the job table (JOB_COLUMNS, plus trace_duration_h and trace_gpu_type).

    `specs` is the GPU spec table and `fleet` the fleet table of src/contracts.py.
    The class, precision, home site, stay_local and deadline are ASSUMPTIONS (see the top of the file).
    Each rule uses a hash of the job or user name and `seed`, so the result is always the same.
    In the result, trace_gpu_type is the name of the card in the spec table ("V100M32" becomes "V100").
    home_site is the plain rule of home_sites(). The scheduler (src/schedule.py) replaces it before
    it saves data/jobs.parquet. This function saves nothing.
    """
    spec = specs.set_index("card_type")
    # Memory of the real card that each job ran on. We look it up BEFORE the type gets the name of
    # its spec row: "V100" (16 GB) and "V100M32" (32 GB) share one spec row.
    # A card type that is not in TRACE_CARD_MEM_GB (only in tests) uses the memory of its spec row.
    real_card_gb = trace["trace_gpu_type"].map(TRACE_CARD_MEM_GB)
    trace = trace.assign(trace_gpu_type=trace["trace_gpu_type"].replace(SPEC_CARD_OF_TRACE_TYPE))
    missing = sorted(set(trace["trace_gpu_type"]) - set(spec.index))
    if missing:
        raise ValueError(f"The GPU spec table has no row for the trace card types {missing}. "
                         f"It has {sorted(spec.index)}. Add the rows to config/gpu_specs.csv.")

    job_class = pd.Series(pick(stable_uniform(trace["job"], f"{seed}:class"), CLASS_SHARES), index=trace.index)

    # Work in H100 hours = hours in the trace x speed of the trace card (H100 = 1.0) for the class.
    speed_column = job_class.map(SPEED_COLUMN)
    speed = pd.Series(np.nan, index=trace.index)
    for column in set(SPEED_COLUMN.values()):
        rows = speed_column == column
        speed[rows] = trace.loc[rows, "trace_gpu_type"].map(spec[column])

    # Memory on each card: the value that we derived from the sensor table (see measured_gpu_memory).
    # If the trace has none: the memory of the real trace card. That is an upper bound, because the
    # job fitted on that card. A derived value above the real card is wrong, so we cut it there too.
    card_gb = real_card_gb.fillna(trace["trace_gpu_type"].map(spec["mem_gb"])).astype(float)
    mem_gb = trace["gpu_mem_gb"].fillna(card_gb).clip(upper=card_gb)

    # stay_local: a share of the users, again by a hash of the user name.
    stay_local = stable_uniform(trace["user"], f"{seed}:local") < STAY_LOCAL_SHARE

    jobs = pd.DataFrame({
        "job": trace["job"],
        "job_class": job_class,
        "work_h100_h": trace["trace_duration_h"] * speed,
        "k_gpus": trace["k_gpus"].astype(int),
        "mem_gb": mem_gb,
        "precision": pick_precision(trace, spec["precisions"], seed),
        "submit_ts": trace["submit_ts"],
        "deadline_ts": deadlines(job_class, trace["submit_ts"], trace["trace_duration_h"]),
        "home_site": home_sites(trace, fleet, seed),
        "stay_local": stay_local,
        "is_mock": False,
        "trace_duration_h": trace["trace_duration_h"],
        "trace_gpu_type": trace["trace_gpu_type"],
    })
    return jobs[JOB_TABLE_COLUMNS].reset_index(drop=True)


def sample_jobs(jobs: pd.DataFrame, target_gpu_hours: float, seed: int = 0) -> pd.DataFrame:
    """Return a random part of the job table with about `target_gpu_hours` of work.

    Work of a job = k_gpus x work_h100_h (H100 GPU hours). We shuffle the jobs, add up their work
    and cut where the sum is closest to the target. The result is sorted by arrival time.
    """
    shuffled = jobs.sample(frac=1, random_state=seed)
    total = (shuffled["k_gpus"] * shuffled["work_h100_h"]).cumsum().to_numpy()
    total = np.concatenate([[0.0], total])  # total[n] = work of the first n jobs
    n = int(np.argmin(np.abs(total - target_gpu_hours)))
    return shuffled.iloc[:n].sort_values(["submit_ts", "job"]).reset_index(drop=True)


def mock_jobs(n: int, sites, seed: int = 0) -> pd.DataFrame:
    """Return `n` INVENTED jobs in the demo week, with the columns of to_jobs and is_mock = True.

    `sites` is a list of site ids, or a table with the column "site". Use this for tests, and as
    the fallback if the trace is not there. Never show these jobs as real.
    """
    rng = np.random.default_rng(seed)
    site_names = list(sites["site"]) if isinstance(sites, pd.DataFrame) else list(sites)
    slots_in_week = int(WEEK / pd.Timedelta(minutes=SLOT_MINUTES))
    submit_ts = pd.Series(DEMO_START + pd.to_timedelta(rng.integers(0, slots_in_week, n) * SLOT_MINUTES, unit="min"))
    hours = pd.Series(np.clip(rng.lognormal(mean=0.0, sigma=1.0, size=n), MIN_DURATION_H, MAX_DURATION_H))
    job_class = pd.Series(rng.choice(list(CLASS_SHARES), n, p=list(CLASS_SHARES.values())))
    jobs = pd.DataFrame({
        "job": [f"mock-{i:05d}" for i in range(n)],
        "job_class": job_class,
        "work_h100_h": hours,  # as if the job ran on the reference card
        "k_gpus": rng.choice([1, 2, 4, 8], n, p=[0.70, 0.15, 0.10, 0.05]),
        "mem_gb": rng.choice([4.0, 8.0, 16.0], n),
        "precision": rng.choice(["fp32", "fp16"], n),
        "submit_ts": submit_ts,
        "deadline_ts": deadlines(job_class, submit_ts, hours),
        "home_site": rng.choice(site_names, n),
        "stay_local": rng.random(n) < STAY_LOCAL_SHARE,
        "is_mock": True,
        "trace_duration_h": hours,
        "trace_gpu_type": REFERENCE_CARD,
    })
    return jobs[JOB_TABLE_COLUMNS].sort_values(["submit_ts", "job"]).reset_index(drop=True)


def main() -> None:
    """Build data/trace_week.parquet and print a short summary of the job table.

    This does NOT write data/jobs.parquet. Only the scheduler writes that file (python -m src.schedule),
    because the scheduler sets the final home sites. Two writers gave two different files before.
    """
    trace = read_trace_week(rebuild=True)
    print(f"NOT written here: {JOBS_PATH}. The scheduler writes it. Run: python -m src.schedule")
    if not (GPU_SPECS_PATH.exists() and FLEET_PATH.exists()):
        print(f"No summary of the job table. It needs {GPU_SPECS_PATH.name} and {FLEET_PATH.name} in config/.")
        return
    jobs = to_jobs(trace, load_gpu_specs(), load_fleet())
    print(f"Job table (not saved): {len(jobs)} jobs, {(jobs['k_gpus'] * jobs['work_h100_h']).sum():.0f} H100 GPU hours.")
    print(f"  memory: {int(trace['gpu_mem_gb'].isna().sum())} jobs have no measurement and get the memory of their "
          f"trace card (an upper bound). {int((trace['gpu_mem_gb'].to_numpy() > jobs['mem_gb'].to_numpy()).sum())} "
          "derived values were above the memory of the real trace card and are cut to it.")
    print("  job classes:", jobs["job_class"].value_counts().to_dict())
    print("  precision:", jobs["precision"].value_counts().to_dict())
    print(f"  stay_local: {jobs['stay_local'].mean():.1%} of the jobs.")
    print("  Home sites are not shown here. The scheduler sets them (src/owners.py).")


if __name__ == "__main__":
    main()
