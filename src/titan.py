"""Get the Titan supercomputer GPU lifetime data (Oak Ridge National Laboratory).

Run:  python -m src.titan

Source: https://github.com/olcf/TitanGPULife  (Ostrouchov et al., "GPU Lifetimes on Titan
Supercomputer: Survival Analysis and Reliability", SC20). Cite the paper when you use the data.

We read two files:
    gc_summary_loc.csv      one row for each GPU board, made by the authors of the study
    titan.gpu.history.txt   the raw records: when each board was put into the machine and taken out

Useful columns of the table that `load_titan()` returns:
    years            the time that the study counts for the board. The study starts in January 2014.
    dead             True if the board failed
    batch            "old" (in the machine from 2012) or "new" (a replacement, 2016 or later)
    col, row, cage   where the board was in the machine room. cage (0, 1 or 2) is the level in the cabinet.
    age_start        OUR column: the age of the board when its counted time starts, in years
    age_end          OUR column: the age of the board when its counted time ends, in years

The age is the time since the board was first put into the machine. Most old boards were put in
in September 2012, so they were about 1.3 years old when the study starts. The study does not count
the time before 2014, because the boards were taken out and repaired two times in that period.

The data has NO temperature values. The failure rate rises from cage 0 to cage 2. The study links
this to the distance from the cool air, which enters at the bottom of the cabinet.
"""

from pathlib import Path

import pandas as pd
import requests

from src.contracts import DATA_DIR

SOURCE = "https://raw.githubusercontent.com/olcf/TitanGPULife/master/data/"
TITAN_PATH = DATA_DIR / "titan" / "gc_summary_loc.csv"
HISTORY_PATH = DATA_DIR / "titan" / "titan.gpu.history.txt"
DAYS_PER_YEAR = 365.25


def _download(path: Path) -> Path:
    """Get one file of the Titan data the first time. Return its path."""
    if not path.exists():
        response = requests.get(SOURCE + path.name, timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return path


def first_installation(history_path: Path) -> pd.Series:
    """Return the time at which each board was first put into the machine, indexed by serial number."""
    history = pd.read_csv(history_path, sep="|", header=None, names=["SN", "place", "put_in", "taken_out"],
                          dtype=str, skipinitialspace=True)
    # The serial number is only on the first row of each board. The rows below it belong to the same board.
    serial = history["SN"].str.strip().replace("", pd.NA).ffill()
    # Rows that report an error have a word in this column and not a time. They get no time here.
    put_in = pd.to_datetime(history["put_in"].str.strip(), format="%m/%d/%Y %H:%M:%S", errors="coerce")
    return put_in.groupby(serial).min()


def load_titan() -> pd.DataFrame:
    """Return the Titan table, with the age of each board. Download the files the first time."""
    gpus = pd.read_csv(_download(TITAN_PATH), dtype={"SN": str})
    first = gpus["SN"].map(first_installation(_download(HISTORY_PATH)))
    age_end = (pd.to_datetime(gpus["last"]) - first).dt.total_seconds() / (DAYS_PER_YEAR * 86400)
    # The counted time is the last part of the life of the board. A board cannot be younger than its counted time.
    gpus["age_end"] = age_end.clip(lower=gpus["years"])
    gpus["age_start"] = gpus["age_end"] - gpus["years"]
    return gpus


def main() -> None:
    gpus = load_titan()
    print(f"GPUs: {len(gpus):,}")
    print(f"GPU-years: {gpus['years'].sum():,.0f}")
    print(f"Failed GPUs: {int(gpus['dead'].sum()):,}")
    print("Age of the boards when the counted time starts, in years (median):")
    print(gpus.groupby("batch")["age_start"].median().round(2).to_string())


if __name__ == "__main__":
    main()
