# fixathon

A tool that helps a customer pick the best data center for a compute job.
"Best" means a balance of three things: price, carbon emissions and hardware wear.

## Start here

1. [docs/SETUP.md](docs/SETUP.md) - how to set up Git and how we work together.
2. [docs/PLAN.md](docs/PLAN.md) - what we build, and the list of tasks.
3. [docs/AI_AGENTS.md](docs/AI_AGENTS.md) - the AI agents that research, build and review, and how to make the task board.
4. [docs/AUTOMATION.md](docs/AUTOMATION.md) - the workflows that run on GitHub by themselves: tests, review, and CI failure reports.
5. [docs/SUBMISSION.md](docs/SUBMISSION.md) - what we hand in, the deadline (Saturday 16:00) and the plan for Saturday.
6. [docs/PITCH.md](docs/PITCH.md) - the pitch, the text for the video, and the questions that a judge can ask.

## Run it

Do the setup in [docs/SETUP.md](docs/SETUP.md) first (Part 1, Step 5). Then:

```bash
streamlit run app.py
```

The app starts with a saved copy of real data: 4 November to 3 December 2026. The copy is in the folder `saved_data/`. You do not need to download anything.

To get newer data, run these, in this order:

```bash
python -m src.build_grid --days 365
```

```bash
python -m src.forecast --days 30
```

```bash
python -m src.replay
```

The first command takes about 5 minutes. It saves each response in `data/cache/`, so a second run is fast.

To get the data of the pitch again, add an end date to the first command: `python -m src.build_grid --days 365 --end 2026-12-04`.

On a Mac, the second command can stop with an error that names `libomp`. The forecast model (LightGBM) needs this library. Install it with `brew install libomp`. The app does not need it: the app reads the forecast from a file.

The app reads the folder `data/` first. If `data/` has no files, it reads `saved_data/`. If that is also empty, it shows MOCK data with a red warning.

**If the numbers in the app are not the numbers in the pitch:** you have old files in `data/`. Run `python -m src.replay` again, or delete the `.parquet` files in `data/`.

To put your newer data into the saved copy (only if the team agrees, because the numbers in the pitch change):

```bash
python -m src.save_data
```

| File | What it does |
|---|---|
| `app.py` | The app: inputs, the best site, charts, the simulated job queue, the replay results |
| `src/style.py`, `.streamlit/config.toml` | The look of the app: the colours of the charts, and the light and the dark theme |
| `src/job_queue.py` | The data for the simulated job queue: a film of the replay, with the invented jobs and the real results |
| `src/job_queue.html`, `.css`, `.js` | The animation of the job queue in the browser. It only draws. It decides nothing. |
| `src/build_grid.py` | Gets the real prices, generation and temperature. Calculates the carbon intensity. |
| `src/forecast.py` | Forecasts the carbon intensity of the next day (LightGBM) |
| `src/as_of_check.py` | Makes the forecast test again with the data as it was at each decision time (the API parameter `as_of`) |
| `src/wear.py` | The hardware wear model: a table of failure rates, counted from the Titan GPU data |
| `config/wear_table.csv` | The table of failure rates. `python -m src.wear` makes it again. |
| `src/rank.py` | Ranks every site and start hour for one job |
| `src/replay.py` | Compares the strategies over the last 30 days, with invented jobs |
| `src/save_data.py` | Writes the small copy of real data into `saved_data/` |
| `docs/DATA_NOTES.md` | What we checked about the data, and its limits |
| `docs/research/` | The findings and open risks for each long job |
| `docs/deck/` | A PowerPoint copy of the pitch deck. [docs/SUBMISSION.md](docs/SUBMISSION.md) says how to make the Google Slides deck. |
| `docs/video/` | A draft of the demo video, with a computer voice. [docs/SUBMISSION.md](docs/SUBMISSION.md) says how to record our own video. |

Run the tests:

```bash
python -m pytest
```
