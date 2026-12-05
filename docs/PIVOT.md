# The pivot: what happened to each file

The new design is in [DESIGN.md](DESIGN.md). The shared formats are in part 2 of `src/contracts.py`.
The pivot is done. This page says what happened to each file.

| File | What happened | Why |
|---|---|---|
| `src/contracts.py` | Rewritten | New tables, constants and signatures. Part 3 keeps the names that the hourly grid table, the carbon forecast and the Titan table still use. |
| `src/rebase.py`, `src/weather.py`, `src/titan.py` | Kept | The data clients and their cache did not change. |
| `src/wear.py` | Kept | The counted Titan failure table. `wear_cost.py` reads it to fit the shape. Its site model (`heat_level`, `wear_per_hour`) is not used any more. |
| `src/baseline.py`, `src/forecast.py`, `src/as_of_check.py`, `src/mock.py` | Kept | The carbon forecast of the first design (five zones). The router does not use it: it plans with the carbon intensity of the last day. |
| `src/build_grid.py` | Extended | `--slots` builds the 15-minute slot table for the eight zones. |
| `src/pue.py` | Rewritten | New function `pue_site` (8 C / 18 C). |
| `src/save_data.py` | Rewritten | Checks the router files and copies them to `saved_data/`. |
| `src/rank.py`, `src/replay.py`, `src/advice.py` and their tests | Deleted | Replaced by `cost.py` and `schedule.py`. The explain panel is one template sentence in the app. |
| `app.py`, `tests/test_app.py` | Rewritten | New screens: savings, timeline, cross-zone replay, one job, what is real. |

New files: `src/jobs.py`, `src/owners.py`, `src/fleet.py`, `src/carbon_price.py`, `src/wear_cost.py`, `src/cost.py`, `src/schedule.py`, `src/capacity.py`, `src/crosszone.py`, `src/views.py`, and a test file for each.

## Not built (cut for time)

- The LLM explain panel. A template sentence replaces it.
- The map. A bar chart shows the same numbers.
- Jobs that pause. Each job runs in one block.
- Sensitivity sweeps other than the carbon price.

## Choices that DESIGN.md leaves open (our assumptions)

- **GPU temperature.** GPU = inlet air + 45 C. With free cooling, inlet air = outside + 10 C, kept between 18 and 27 C. With no free cooling, inlet air = 22 C. See `gpu_temp_c` in `src/contracts.py`.
- **Wake-up power.** The job that wakes a sleeping server pays all of its idle power (m = 1).
- **Temperature.** One place for each zone. Sites in the same zone share it. The scheduler plans with the real temperature: we assume that a weather forecast for a few days is good enough.
- **Online inference deadline.** Submit + 1.5 x its runtime in the trace. This is the tightest deadline. On the card of the trace the job cannot wait. On a faster card it has a little room.
- **Runtime.** The scheduler knows the exact runtime of a job when it arrives (it comes from the trace). A real scheduler has only an estimate.
- **Queue of the baseline.** First come, first served at the home site. A real operator may run urgent jobs first. Then fewer baseline jobs would be late.
- **Start of the week.** The fleet is empty on Monday 23 November: there is no queue from the week before.
- **Weibull.** One shape and one scale for all card types. The shape (3.918) is fitted to the Titan data. The scale is the Titan fit too (7.91 years), read as full-load hours: 69,292 hours. With it, the failure rate of the oldest card in the fleet stays below the limit that DESIGN.md names (1e-5 for each GPU-hour). The app also shows a harsher scale (1e-6 for each hour at 10,000 hours).
- **Cost of a start.** One start cost for each job, not for each card (DESIGN.md: `n_starts x C_cycle`).
- **Flat costs** (restart 5 EUR, start 0.002 EUR, move 0.02 EUR, transfer time 0.5 h): placeholders. We have no source for them.
- **The fleet.** 136 cards at 8 sites, invented (`python -m src.fleet`). We chose the size so that the jobs of the week need 62 % of the work that the fleet can do in a week. DESIGN.md asks for a fleet that is 50 to 70 % busy.
- **Home sites.** The trace has users, not sites. Each user gets one home site where all its jobs fit. We spread the users so that every site gets the same share of work for its size (`src/owners.py`). A random spread gave one small site far more work than it can do, and that made the baseline look worse than it should.
- **Job classes.** The trace does not say if a job is training or inference. We draw the class at random with a fixed seed. This decides the deadline of a job.
- **Capacity impact.** We report three cases: each owner alone and every job runs at once, each owner alone but jobs may wait inside their deadline, and one shared pool. The careful number is the difference between the last two.
- **What the scheduler knows.** Day-ahead prices up to the end of the last published day (the next day is known from 16:00 UTC). After that it expects the prices of the last known day again. Carbon intensity: the values of the last known 24 hours, which are 2 hours old.
