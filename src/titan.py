"""Get the Titan supercomputer GPU lifetime data (Oak Ridge National Laboratory).

Run:  python -m src.titan

Source: https://github.com/olcf/TitanGPULife  (Ostrouchov et al., "GPU Lifetimes on Titan
Supercomputer: Survival Analysis and Reliability", SC20). Cite the paper when you use the data.

The table has one row for each GPU. Useful columns:
    years            how long the GPU was in the machine
    dead             True if the GPU failed
    batch            "old" (installed 2012) or "new" (a replacement)
    col, row, cage   where the GPU was in the machine room. cage (0, 1 or 2) is the level in the cabinet.
The data has NO temperature values. The failure rate rises from cage 0 to cage 2. The study links
this to the distance from the cool air.
"""

import pandas as pd
import requests

from src.contracts import DATA_DIR

URL = "https://raw.githubusercontent.com/olcf/TitanGPULife/master/data/gc_summary_loc.csv"
TITAN_PATH = DATA_DIR / "titan" / "gc_summary_loc.csv"


def load_titan() -> pd.DataFrame:
    """Return the Titan table. Download it the first time."""
    if not TITAN_PATH.exists():
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        TITAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        TITAN_PATH.write_bytes(response.content)
    return pd.read_csv(TITAN_PATH, dtype={"SN": str})


def main() -> None:
    gpus = load_titan()
    print(f"GPUs: {len(gpus):,}")
    print(f"GPU-years: {gpus['years'].sum():,.0f}")
    print(f"Failed GPUs: {int(gpus['dead'].sum()):,}")


if __name__ == "__main__":
    main()
