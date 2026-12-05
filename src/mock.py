"""Make MOCK data so that the app and the ranker can run before the real data is ready.

Run:  python -m src.mock

The values are invented. Every row has is_mock = True. Never show them as real.
"""

import numpy as np
import pandas as pd

from src.contracts import DATA_DIR, FORECAST_PATH, GRID_PATH, ZONES

# Invented typical levels for each zone: (price EUR/MWh, carbon g/kWh, temperature C).
_LEVELS = {
    "SE-SE3": (45.0, 30.0, 4.0),
    "NO-NO1": (50.0, 25.0, 2.0),
    "FR": (70.0, 60.0, 9.0),
    "DE-LU": (85.0, 380.0, 7.0),
    "PL": (95.0, 650.0, 5.0),
}


def make_mock_grid(days: int = 30, start: str = "2026-11-01", seed: int = 0) -> pd.DataFrame:
    """Return an hourly grid table with invented values for all zones."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    hour = ts.hour.to_numpy()
    # Two daily peaks for the price, one midday dip for carbon (solar).
    price_shape = 1 + 0.25 * np.sin((hour - 7) / 24 * 4 * np.pi)
    carbon_shape = 1 - 0.20 * np.exp(-((hour - 12) ** 2) / 18)
    temp_shape = 3 * np.sin((hour - 9) / 24 * 2 * np.pi)

    frames = []
    for zone in ZONES:
        price, carbon, temp = _LEVELS[zone]
        frames.append(
            pd.DataFrame(
                {
                    "ts": ts,
                    "zone": zone,
                    "price_eur_mwh": price * price_shape * rng.normal(1, 0.15, len(ts)),
                    "ci_g_kwh": np.clip(carbon * carbon_shape * rng.normal(1, 0.12, len(ts)), 5, None),
                    "temp_c": temp + temp_shape + rng.normal(0, 1.5, len(ts)),
                    "is_mock": True,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_mock_forecast(grid: pd.DataFrame, horizon_h: int = 24, seed: int = 1) -> pd.DataFrame:
    """Return a forecast table: the grid values with invented forecast errors."""
    rng = np.random.default_rng(seed)
    out = grid[["ts", "zone", "price_eur_mwh", "ci_g_kwh"]].copy()
    out["price_eur_mwh"] *= rng.normal(1, 0.08, len(out))
    out["ci_g_kwh"] *= rng.normal(1, 0.10, len(out))
    out["horizon_h"] = horizon_h
    out["is_mock"] = True
    return out


def main() -> None:
    from src.forecast import backtest  # here and not at the top: the other functions do not need LightGBM

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Do not replace real data with mock data by accident.
    if GRID_PATH.exists() and not pd.read_parquet(GRID_PATH, columns=["is_mock"])["is_mock"].all():
        raise SystemExit(f"{GRID_PATH} has REAL data. Delete the file first if you want mock data.")
    grid = make_mock_grid()
    forecast = backtest(grid, days=8)  # the same steps as for real data, so the app and the replay can read the file
    grid.to_parquet(GRID_PATH, index=False)
    forecast.to_parquet(FORECAST_PATH, index=False)
    print(f"MOCK data written: {len(grid)} grid rows, {len(forecast)} forecast rows.")
    print("These values are invented. Do not show them as real.")


if __name__ == "__main__":
    main()
