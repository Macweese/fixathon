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
| `app.py`, `tests/test_app.py` | Rewritten | New screens: Live (the job queue), Savings, Checks, Fleet, Timeline, Replay, Job, Data. |

New files: `src/jobs.py`, `src/owners.py`, `src/fleet.py`, `src/carbon_price.py`, `src/wear_cost.py`, `src/cost.py`, `src/schedule.py`, `src/capacity.py`, `src/crosszone.py`, `src/views.py`, and a test file for each.

Added after the pivot: `src/job_queue.py` with `job_queue.html`, `.css` and `.js` (the screen 'Live'), `src/style.py` and `.streamlit/config.toml` (the look of the app, light and dark). Every screen has the layout of the live job queue: a bar with buttons, one quiet line, number tiles, panels. The job queue is a film of the result files: it shows the real jobs and the placements of the scheduler. It runs no scheduler and it invents no job.

## Not built (cut for time)

- The LLM explain panel. A template sentence replaces it.
- The map. A bar chart shows the same numbers.
- Jobs that pause. Each job runs in one block.
- Sensitivity sweeps other than the carbon price.

## Choices that DESIGN.md leaves open (our assumptions)

- **GPU temperature.** GPU = inlet air + 45 C. With free cooling, inlet air = outside + 10 C, kept between 18 and 27 C. With no free cooling, inlet air = 22 C. See `gpu_temp_c` in `src/contracts.py`.
- **Wake-up power.** The job that wakes a sleeping server pays all of its idle power (m = 1). No site of the fleet sleeps now (every site is a data center that stays on), so this rule decides nothing in the result.
- **Temperature.** One place for each zone. Sites in the same zone share it. The scheduler plans with the real temperature: we assume that a weather forecast for a few days is good enough.
- **Online inference deadline.** Submit + 1.5 x its runtime in the trace. This is the tightest deadline. On the card of the trace the job cannot wait. On a faster card it has a little room.
- **Runtime.** The scheduler knows the exact runtime of a job when it arrives (it comes from the trace). A real scheduler has only an estimate.
- **Queue of the baseline.** First come, first served at the home site. A real operator may run urgent jobs first. Then fewer baseline jobs would be late.
- **Start of the week.** The fleet is empty on Monday 23 November: there is no queue from the week before.
- **Weibull.** One shape and one scale for all card types. The shape (3.918) is fitted to the Titan data. The scale is the Titan fit too (7.91 years), read as full-load hours: 69,292 hours. With it, the failure rate of the oldest card in the fleet stays below the limit that DESIGN.md names (1e-5 for each GPU-hour). The app also shows a harsher scale (1e-6 for each hour at 10,000 hours).
- **Cost of a start.** One start cost for each job, not for each card (DESIGN.md: `n_starts x C_cycle`).
- **Flat costs** (restart 5 EUR, start 0.002 EUR, move 0.02 EUR, transfer time 0.5 h): placeholders. We have no source for them.
- **The fleet.** 256 cards at 8 sites, invented (`python -m src.fleet`). Every site is a data center of the same kind and has the same 32 cards: 8 H100, 8 A100, 12 V100, 2 RTX 4090 and 2 RTX 3090. So the sites differ only in their grid (price, carbon) and their weather. The saving of the router cannot come from the way we laid out the fleet. The first fleet had old cards in the cheap north and new cards in the dear south, and two sites with a higher grid fee. That fleet helped the router.
- **The mix of cards.** The share of each group of cards follows a real cluster: the Alibaba cluster that our jobs come from (6,742 GPUs in 2020, counted in the file `pai_machine_spec.csv` of the trace). Real cluster / our site: newest generation 28.4 % / 25.0 %, one generation older 23.7 % / 25.0 %, older cards 33.2 % / 37.5 %, small cards 14.7 % / 12.5 %. Two things are assumed. First: a fleet of today has the same shares. Second: which card of today stands for each group (H100, A100, V100, and the consumer cards RTX 4090 and RTX 3090 for the small T4).
- **Why 32 cards at a site.** A job of the trace needs up to 8 GPUs in one server, and half of the work is in jobs with 5 or more GPUs. So each site needs one server with 8 fast cards. In the real cluster the newest generation is 28 % of the cards, and 8 of 32 cards is 25 %.
- **How busy the fleet is.** The jobs of the week need 37 % of the work that the fleet can do in a week. The first fleet was at 62 %. So the baseline has more free cards now, and fewer of its jobs are late.
- **Home sites.** The trace has users, not sites. Each user gets one home site where all its jobs fit. We spread the users so that every site gets about the same work (`src/owners.py`). Two users of the trace are very large: one of them alone needs more than half of a site. The sites are equal, so the rule cannot say which site gets them. The result depends on it: a large owner in a zone with dirty power gains the most from the router. So `python -m src.schedule` runs all 8 choices. The app shows the choice that is closest to the mean of the 8 runs. It also shows the range.
- **The scaled saving.** The app multiplies the saving of the week by 26.3. This is the size of the real cluster of the trace (6,742 GPUs) divided by the size of our fleet (256 cards). It is the saving of 26 copies of our fleet and its jobs. It is an estimate: we did not simulate a fleet of that size. We do not scale the number of GPUs that are not bought, and we do not scale to a year. It assumes that the large fleet is as busy as ours (37 %) and has the same kind of jobs. It is not the saving of the real cluster: our jobs are 10 % of the GPU hours of its week (see [DATA_NOTES.md](DATA_NOTES.md)).
- **Job classes.** The trace does not say if a job is training or inference. We draw the class at random with a fixed seed. This decides the deadline of a job.
- **Capacity impact.** We report three cases: each owner alone and every job runs at once, each owner alone but jobs may wait inside their deadline, and one shared pool. The careful number is the difference between the last two.
- **What the scheduler knows.** Day-ahead prices up to the end of the last published day (the next day is known from 16:00 UTC). After that it expects the prices of the last known day again. Carbon intensity: the values of the last known 24 hours, which are 2 hours old.
