# Saved copy of real data

These three files are a small copy of real data. With them, the app starts at once: no downloads, no API limits, no waiting.

| File | What it has |
|---|---|
| `grid.parquet` | Real day-ahead prices, carbon intensity and temperature for five zones, for each hour from 4 November to 3 December 2026 |
| `forecast.parquet` | Our carbon forecast for the same days, with the real values next to it |
| `replay.parquet` | The result of the replay: where each strategy sent each job |

## Where the data comes from

- Prices and generation: ENTSO-E Transparency Platform, read with the Rebase Grid API.
- Carbon intensity: calculated by us from the generation and the emission factors in `config/emission_factors.csv`.
- Temperature: Open-Meteo.
- The customer jobs in the replay are invented. The site values (PUE, age, capacity) are a scenario.

## Rules

- This is real data. It never has `is_mock = True`.
- Do not change the files by hand. To make a new copy, run the three build commands in the main README, and then `python -m src.save_data`.
- A test checks that `replay.parquet` is the result of the code on this data. If you change the replay code, the test tells you to make a new copy.
