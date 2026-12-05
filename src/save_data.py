"""Save a copy of the router files in saved_data/, so that the app starts without downloads.

Run:  python -m src.save_data

Run it after `python -m src.build_grid --slots` and `python -m src.schedule`.
The copy is in Git. The folder data/ is not in Git.
The script first checks that the four files belong together. It saves nothing if they do not.
"""

import json
import shutil

from src.contracts import (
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


def main() -> None:
    check()
    SAVED_DIR.mkdir(exist_ok=True)
    for path in FILES:
        target = SAVED_DIR / path.name
        shutil.copy(path, target)
        print(f"{target}: {target.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
