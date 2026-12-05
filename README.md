# reGPU

reGPU is an idle-GPU compute router.
It sends each compute job to a GPU that already exists and is idle.
It picks the site and the hour where the sum of electricity, carbon and hardware wear is lowest.
We submit to Track 2A (ABB, Reinvent Industrial Processes).

## Start here

1. [docs/DESIGN.md](docs/DESIGN.md) - the design. It is the source of truth.
2. [docs/PIVOT.md](docs/PIVOT.md) - what changed from the first design, and the assumptions that we made.
3. [docs/PITCH.md](docs/PITCH.md) - the pitch, the result, the text for the video, and the questions that a judge can ask.
4. [docs/SUBMISSION.md](docs/SUBMISSION.md) - what we hand in, the deadline (Saturday 16:00) and the plan for Saturday.
5. [docs/SETUP.md](docs/SETUP.md) - how to set up Git and how we work together.
6. [docs/AI_AGENTS.md](docs/AI_AGENTS.md) and [docs/AUTOMATION.md](docs/AUTOMATION.md) - the AI agents and the workflows on GitHub.

[docs/PLAN.md](docs/PLAN.md) is the plan of the first design. It is history.

## Run it

Do the setup in [docs/SETUP.md](docs/SETUP.md) first (Part 1, Step 5). Then:

```bash
streamlit run app.py
```

The app starts with a saved copy of the results in the folder `saved_data/`. You do not need to download anything.
The copy has one week of real jobs (23 to 29 November 2026) and real grid data (4 November to 3 December 2026).

The app reads the folder `data/` first. If `data/` does not have the four router files, it reads `saved_data/`.

**If the numbers in the app are not the numbers in the pitch:** you have other files in `data/`. Delete `data/slots.parquet`, `data/jobs.parquet`, `data/placements.parquet` and `data/results.json`. Then the app reads the saved copy.

## The website

The website is the app itself, on GitHub Pages: https://macweese.github.io/fixathon/

It runs `app.py` with the saved results in `saved_data/` inside the browser, with [stlite](https://github.com/whitphx/stlite) (Streamlit and Python in the browser). So it looks and works exactly like `streamlit run app.py`.
The first visit takes about 30 seconds: the browser downloads Python and the packages. Build it and look at it on your own computer:

```bash
python -m src.build_site
```

```bash
python -m http.server -d _site 8000
```

Then open http://localhost:8000. The workflow "Website" (`.github/workflows/pages.yml`) builds the page again and publishes it after each push to `main`.
Before the first run, an owner of the repository must set **Settings > Pages > Source** to **GitHub Actions**.

## Make the results again

Run these in this order. Each one saves its network responses in `data/cache/`, so a second run is fast.

```bash
python -m src.build_grid --slots
```

This gets the prices, the generation and the temperature for the eight zones, in 15-minute slots.

```bash
python -m src.jobs
```

This builds one week of jobs from the Alibaba GPU trace. The first run downloads about 500 MB. You can skip this command: the week is also in `saved_data/trace_week.parquet`.

```bash
python -m src.schedule
```

This places every job with four strategies and writes the result files. It also runs the checks that the app shows: the eight ways to place the large job owners, other move costs, other random draws and one lever at a time. It takes about 10 minutes. It reads the carbon price of today. If it cannot read it, it uses a saved price and says so.

To put your results into the saved copy (only if the team agrees, because the numbers in the pitch change):

```bash
python -m src.save_data
```

### The screen "Batching"

The screen "Batching" shows a second model, tested apart from the router: the batch scheduler groups small jobs into batches of 1, 2, 4 or 8. It reads `batching.json` (in `data/`, else in `saved_data/`). To make it again:

```bash
python -m src.build_grid
python -m src.forecast --days 180
python -m src.batch_model
```

The last command trains the model on the older days and tests it on the newest 30 days (about 20 minutes). It writes `data/batching.json`. `python -m src.save_data` copies it to `saved_data/`. Details and the findings are in [docs/research/L6.md](docs/research/L6.md).

## The files

| File | What it does |
|---|---|
| `app.py`, `src/views.py` | The app. Its screens: Live (the job queue), Savings, Checks, Fleet, Timeline, Replay, Job and Data. The buttons at the top choose one. |
| `src/job_queue.py` | The data of the live job queue: a film of the result files. The real jobs arrive one after the other. Each site has one row for each of its cards. |
| `src/job_queue.html`, `.css`, `.js` | The animation of the job queue in the browser. It only draws. It decides nothing. |
| `src/style.py`, `.streamlit/config.toml` | The look of the app: the colours, the light and the dark theme, and the parts of a screen (tiles, panels, bars, tables). Every screen has the layout of the live job queue. |
| `src/contracts.py` | The shared table formats, constants and small formulas. Other files are built against it. |
| `src/build_grid.py` | Gets the real prices, generation and temperature. Calculates the carbon intensity. |
| `src/jobs.py` | Reads one week of real jobs from the Alibaba GPU trace and gives each job a class and a deadline (our rules) |
| `src/owners.py` | Gives each user of the trace a home site (our rule) |
| `src/fleet.py` | Writes the GPU spec table (real values) and the fleet and site tables (invented) in `config/`. Every site has the same cards. The mix of cards follows the real cluster of the job trace. |
| `src/pue.py` | Cooling: the PUE of a site for an outside temperature |
| `src/carbon_price.py` | Reads the EU carbon price |
| `src/wear_cost.py` | The wear cost: a Weibull failure curve, fitted to the Titan GPU data |
| `src/cost.py` | The cost of one placement: electricity + carbon + wear + move, in EUR |
| `src/schedule.py` | The scheduler and the four strategies. Writes the result files. |
| `src/scheduler.py`, `src/cluster.py` | The batch scheduler: groups small jobs into batches and plans a site, a server and a start hour for each batch (invented jobs, hourly grid of the first design) |
| `src/batch_model.py` | Trains and tests the model that picks the batch size (LightGBM). Writes `data/batching.json` for the screen "Batching". |
| `src/capacity.py` | Counts the new GPUs that the owners must buy, alone and as one pool |
| `src/crosszone.py` | Replays one job on an old card and on a new card over a real day |
| `src/save_data.py` | Checks the result files and copies them to `saved_data/` |
| `src/build_site.py`, `site/index.html` | The website: packs the app and `saved_data/` into `_site/`, with a page that runs the app in the browser |
| `src/forecast.py`, `src/baseline.py`, `src/as_of_check.py` | The carbon forecast of the first design (LightGBM, five zones). The router does not use it. |
| `src/wear.py`, `src/titan.py`, `config/wear_table.csv` | The Titan failure table. `src/wear_cost.py` fits its curve to this table. |
| `docs/DATA_NOTES.md` | What we checked about the data, and its limits |
| `docs/research/` | The findings of the first design |
| `docs/deck/` | A PowerPoint copy of the pitch deck. [docs/SUBMISSION.md](docs/SUBMISSION.md) says how to make the Google Slides deck. |
| `docs/video/` | A draft of the demo video. [docs/SUBMISSION.md](docs/SUBMISSION.md) says how to record our own video. |

Run the tests:

```bash
python -m pytest
```
