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

Without data files, the app shows MOCK data with a red warning. To get the real data, run these one time, in this order:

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

| File | What it does |
|---|---|
| `app.py` | The app: inputs, the best site, charts, the replay results |
| `src/build_grid.py` | Gets the real prices, generation and temperature. Calculates the carbon intensity. |
| `src/forecast.py` | Forecasts the carbon intensity of the next day (LightGBM) |
| `src/wear.py` | The hardware wear model, learned from the Titan GPU data |
| `src/rank.py` | Ranks every site and start hour for one job |
| `src/replay.py` | Compares four strategies over the last weeks |
| `docs/DATA_NOTES.md` | What we checked about the data, and its limits |
| `docs/research/` | The findings and open risks for each long job |

Run the tests:

```bash
python -m pytest
```
