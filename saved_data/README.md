# Saved copy of the router files

With these files, the app starts at once: no downloads, no API limits, no waiting.

| File | What it has |
|---|---|
| `slots.parquet` | Real day-ahead prices, carbon intensity and temperature for eight zones, for each 15 minutes from 4 November to 3 December 2026 |
| `trace_week.parquet` | One week of real GPU jobs from the Alibaba trace: size, length, arrival time, user |
| `jobs.parquet` | The same jobs in the format of the router, with a class, a deadline and a home site (our rules) |
| `placements.parquet` | Where and when each strategy runs each job, and what it costs |
| `results.json` | The totals that the app shows, the carbon price and the numbers of the cost model |
| `batching.json` | The totals of the batch scheduler and its model on 30 test days (screen "Batching"). The jobs are invented; the prices and the carbon intensity are real. Made by `python -m src.batch_model`. |

## Where the data comes from

- Prices and generation: ENTSO-E Transparency Platform, read with the Rebase Grid API.
- Carbon intensity: calculated by us from the generation and the emission factors in `config/emission_factors.csv`.
- Temperature: Open-Meteo.
- Jobs: Alibaba cluster trace `cluster-trace-gpu-v2020` (https://github.com/alibaba/clusterdata). Its licence is Creative Commons Attribution 4.0. The paper is: Weng and others, "MLaaS in the Wild", NSDI 2022. We changed the data: we took one week, kept the jobs that fit our rules, and moved the dates to 23 to 29 November 2026.
- The GPU fleet, the sites, the home site of each job, the job classes and the deadlines are invented. They are in `config/` and in the code, with `is_mock = True` where a table has that column. One thing in the fleet is real: the share of each group of cards. It follows the cluster of the job trace (6,742 GPUs, file `pai_machine_spec.csv`).
- `results.json` also has the size of that real cluster against our fleet (the key `scale`: 26.3 times). The app multiplies the saving of the week by this number. The product is an estimate: nobody simulated a fleet of that size.

## Rules

- The slot table and the job sizes are real data. They never have `is_mock = True`.
- Do not change the files by hand. To make a new copy, run the commands in the main README, and then `python -m src.save_data`.
- `python -m src.save_data` checks that the files belong together before it copies them.
