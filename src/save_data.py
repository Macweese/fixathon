"""Save a copy of the router files in saved_data/, so that the app starts without downloads.

Run:  python -m src.save_data

Run it after `python -m src.build_grid --slots` and `python -m src.schedule`.
The copy is in Git. The folder data/ is not in Git.
The script first checks that the four files belong together. It saves nothing if they do not.
It also copies data/batching.json (from `python -m src.batch_model`) if it is there.
A run with only data/batching.json copies only that file.
"""

import json
import shutil

from src.contracts import (
    BATCHING_PATH,
    JOBS_PATH,
    PLACEMENTS_PATH,
    RESULTS_PATH,
    SAVED_DIR,
    SLOTS_PATH,
    STRATEGIES,
    load_jobs,
    load_placements,
    load_slots,
)

FILES = (SLOTS_PATH, JOBS_PATH, PLACEMENTS_PATH, RESULTS_PATH)


def check() -> None:
    """Stop with a clear message if the files in data/ are mock data or do not belong together."""
    slots, jobs, placements = load_slots(), load_jobs(), load_placements()
    results = json.loads(RESULTS_PATH.read_text())
    if slots["is_mock"].any() or jobs["is_mock"].any():
        raise SystemExit("The files in data/ have MOCK data. We save only real data.")
    for strategy in STRATEGIES:
        rows = placements[placements["strategy"] == strategy]
        if len(rows) != len(jobs) or set(rows["job"]) != set(jobs["job"]):
            raise SystemExit(f"The placements of '{strategy}' are not for the jobs in {JOBS_PATH.name}. Run `python -m src.schedule` again.")
        if abs(rows["total_eur"].sum() - results["summary"][strategy]["total_eur"]) > 0.01:
            raise SystemExit(f"{RESULTS_PATH.name} does not match the placements of '{strategy}'. Run `python -m src.schedule` again.")


def copy(path) -> None:
    """Copy one file from data/ to saved_data/ and say how large it is."""
    SAVED_DIR.mkdir(exist_ok=True)
    target = SAVED_DIR / path.name
    shutil.copy(path, target)
    print(f"{target}: {target.stat().st_size / 1000:.0f} kB")


def main() -> None:
    has_router = any(path.exists() for path in FILES)
    if not has_router and not BATCHING_PATH.exists():
        raise SystemExit("data/ has no files to save. Run `python -m src.schedule` or `python -m src.batch_model` first.")
    if has_router:
        check()
        for path in FILES:
            copy(path)
    else:
        print("data/ has no router files: the saved copy of the router is not changed.")
    if BATCHING_PATH.exists():
        batching = json.loads(BATCHING_PATH.read_text())
        if batching.get("grid_is_mock"):
            raise SystemExit(f"{BATCHING_PATH.name} was made from MOCK grid data. We save only real data.")
        copy(BATCHING_PATH)


if __name__ == "__main__":
    main()
