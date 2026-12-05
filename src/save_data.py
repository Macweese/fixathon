"""Save a small copy of the real data in saved_data/, so that the app starts without downloads.

Run:  python -m src.save_data

Run it after `python -m src.build_grid`, `python -m src.forecast` and `python -m src.replay`.
The copy has only the days that the app shows. It is in Git. The folder data/ is not in Git.
"""

import pandas as pd

from src.contracts import FORECAST_PATH, GRID_PATH, SAVED_DIR, load_forecast, load_grid
from src.replay import REPLAY_PATH


def main() -> None:
    grid, forecast, replay = load_grid(), load_forecast(), pd.read_parquet(REPLAY_PATH)
    if grid["is_mock"].any() or forecast["is_mock"].any() or replay["is_mock"].any():
        raise SystemExit("The files in data/ have MOCK data. We save only real data.")
    if set(replay["made_at"]) - set(forecast["made_at"]):
        raise SystemExit("The replay has days that are not in the forecast. Run `python -m src.replay` again.")

    shown = grid[grid["ts"].between(forecast["ts"].min(), forecast["ts"].max())]  # the app shows only these days
    SAVED_DIR.mkdir(exist_ok=True)
    for table, path in [(shown, GRID_PATH), (forecast, FORECAST_PATH), (replay, REPLAY_PATH)]:
        target = SAVED_DIR / path.name
        table.to_parquet(target, index=False)
        print(f"{target}: {len(table):,} rows, {target.stat().st_size / 1000:.0f} kB")
    print(f"Saved real data from {forecast['ts'].min()} to {forecast['ts'].max()}.")


if __name__ == "__main__":
    main()
