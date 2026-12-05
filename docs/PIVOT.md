# The pivot: what happens to each file

The new design is in [DESIGN.md](DESIGN.md). The shared formats are in part 2 of `src/contracts.py`.
A file is deleted only when the file that replaces it works.

| File | What happens | Why |
|---|---|---|
| `src/contracts.py` | Rewritten (done) | New tables, constants and signatures. Part 3 keeps the old names until `rank.py` and `replay.py` are deleted. |
| `src/rebase.py` | Keep | The Rebase client and its cache do not change. |
| `src/weather.py` | Keep | Open-Meteo client. |
| `src/titan.py` | Keep | Titan data, the source of the Weibull shape. |
| `src/wear.py` | Keep | The counted Titan failure table. `wear_cost.py` reads it to fit the shape. Its site model (`heat_level`, `wear_per_hour`) is not used any more. |
| `src/baseline.py`, `src/forecast.py` | Keep | The carbon forecast is still the one machine learning model. It covers the five old zones only. |
| `src/build_grid.py` | Extend | Add the 15-minute slot table for the eight zones. Keep the carbon intensity code. |
| `src/pue.py` | Rewrite | New function `pue_site` (8 C / 18 C). The old `pue` stays until `rank.py` is deleted. |
| `src/mock.py` | Rewrite | Mock slots, jobs and fleet in the new formats. |
| `src/save_data.py` | Rewrite | Save the new tables. |
| `src/rank.py` | Delete | Replaced by `cost.py` and `schedule.py`. |
| `src/replay.py` | Delete | Replaced by `schedule.py` with the four strategies. |
| `src/advice.py` | Delete | The explain panel becomes one template sentence in the app. |
| `app.py` | Rewrite | New screens: timeline, savings panel, cross-zone replay. |
| `tests/test_contracts.py` | New (done) | |
| `tests/test_data.py`, `tests/test_forecast.py`, `tests/test_wear.py` | Keep | They test files that stay. |
| `tests/test_foundation.py`, `tests/test_replay.py`, `tests/test_advice.py` | Delete with their source files | |
| `tests/test_app.py` | Rewrite | |

New files: `src/jobs.py`, `src/fleet.py`, `src/carbon_price.py`, `src/wear_cost.py`, `src/cost.py`, `src/schedule.py`, `src/capacity.py`.

## Not built (cut for time)

- The LLM explain panel. A template sentence replaces it.
- The map. A bar chart shows the same numbers.
- Jobs that pause. Each job runs in one block.
- Sensitivity sweeps other than the carbon price.

## Choices that DESIGN.md leaves open (our assumptions)

- **GPU temperature.** GPU = inlet air + 45 C. With free cooling, inlet air = outside + 10 C, kept between 18 and 27 C. With no free cooling, inlet air = 22 C. See `gpu_temp_c` in `src/contracts.py`.
- **Wake-up power.** The job that wakes a sleeping server pays all of its idle power (m = 1).
- **Temperature.** One place for each zone. Sites in the same zone share it.
- **Online inference deadline.** Submit + 1.5 x runtime, so the job cannot wait.
- **Weibull.** One shape and one scale for all card types. The shape comes from the Titan data.
- **Flat costs** (restart, cycle, move, transfer time): the values in `Params` are placeholders.
