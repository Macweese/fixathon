# Project plan

## What we build

A tool that helps a customer pick the best data center for a compute job.

The customer gives a job (for example: 50 kW, 6 hours, must finish in the next 24 hours).
The tool compares five data center sites and gives a ranked list. It uses three factors:

1. **Price** - the cost of the electricity for the job.
2. **Carbon** - the CO2 that the electricity causes.
3. **Wear** - how much the job shortens the life of the hardware.

The customer sets how important each factor is with three sliders.

**The claim we want to prove in the demo:**
"In a replay of 30 real days, our 3-factor router is better than a price-only router and a carbon-only router on total cost and total CO2."

## What changed during the build

This file is the plan from the start of the hackathon. Some parts changed during the build. This table lists them.
The sections below it still have the first plan.

| The plan | What we built | Read more |
|---|---|---|
| The claim: our router is better than a price-only router and a carbon-only router on total cost and total CO2. | Not true in this form. The price-only router has the lowest electricity cost. The carbon-only router has the lowest CO2. Our router is the only one of the three that also reduces the hardware wear, and it has the lowest sum of electricity cost and wear. | [research/L4.md](research/L4.md) |
| L2: a survival model, fitted on the Titan data. | A table of failure rates, counted from the Titan data. Nothing is fitted. The rates are a bad case: the old Titan boards had a part that corroded. | [research/L2.md](research/L2.md) |
| L2: the outside temperature and the cooling decide how hot a site runs. | The load of the site decides the heat level. Hot weather can add to it. This step is our assumption. | [research/L2.md](research/L2.md) |
| L3: a forecast of the price and of the carbon intensity. | A forecast of the carbon intensity only. The day-ahead prices of the next day are published, so we read them. | [research/L3.md](research/L3.md) |
| L4: four strategies, each with a capacity limit. | "Always Frankfurt" has no capacity limit, so that every job is compared. The three other strategies have the limit. | [research/L4.md](research/L4.md) |
| Where the AI is: the forecast model and the wear model. | The machine learning model is the carbon forecast. The wear model is a counted table. The ranker is simple math. | [PITCH.md](PITCH.md) |
| Emission factors: IPCC values. | IPCC values. For the fuel type "other": the values of Electricity Maps. | [DATA_NOTES.md](DATA_NOTES.md) |
| Not in the first plan. | L6: a batch scheduler for GPU jobs, and a model that picks the batch size. The jobs and the servers are invented. It is not in the app. | [research/L6.md](research/L6.md) |

## Proposed decisions

These are proposals. Change them in the first 30 minutes if the team does not agree. After that, they are fixed.

| Topic | Decision |
|---|---|
| Track | Track 3 (Rebase Energy) |
| Sites | Stockholm `SE-SE3`, Oslo `NO-NO1`, Paris `FR`, Frankfurt `DE-LU`, Warsaw `PL` (the zone ids of the Rebase Grid API) |
| Tools | Python, pandas, LightGBM, Streamlit. One repo. |
| Where the AI is | The forecast model and the wear model. The ranker is simple math, and we say so. |

## What is real and what is assumed

We must be honest about this in the pitch. The brief asks for it.

| Input | Type |
|---|---|
| Electricity price | Real data (Rebase Grid API) |
| Generation by fuel type | Real data (Rebase Grid API) |
| Emission factor per fuel | Published values (IPCC) |
| Outside temperature | Real data (Open-Meteo) |
| Hardware failures | Real data (Titan supercomputer GPU lifetimes, Oak Ridge National Laboratory) |
| How much heat adds to wear | Our assumption (the Titan data has no temperature values) |
| Cooling model (PUE) | Our assumption |
| Age, size and load of each data center | Our assumption (a scenario) |

## Not checked yet

- **Rebase API:** we did not confirm that price and generation data exist for all five zones. Task Q4 checks this.
- **Wear and temperature:** the Titan data shows that GPUs in the warmer positions of a cabinet fail more often. It has no temperature values. A formula that links degrees to wear is our assumption. Job L2 checks how large the effect is. The sources that we checked are in [research/wear-sources.md](research/wear-sources.md).
- **"Embodied carbon is 30-50 % of server emissions":** this number came from an AI chat. Find a real source before it goes on a slide (task Q12).

## Shared formats

All tasks use these formats. Then each person can work alone, and the parts fit together later.

**`data/grid.parquet`** - one row for each hour and zone.

| Column | Meaning |
|---|---|
| `ts` | Start of the hour, in UTC |
| `zone` | For example `SE-SE3` |
| `price_eur_mwh` | Day-ahead price |
| `ci_g_kwh` | Carbon intensity, gram CO2e per kWh |
| `temp_c` | Outside temperature at the site |

**`data/forecast.parquet`** - the same columns as above (without `temp_c`), plus `horizon_h` (how many hours ahead the forecast was made).
The column `ci_g_kwh` is our forecast. The column `price_eur_mwh` is the published day-ahead price.
`python -m src.forecast` adds four columns that the replay needs: `made_at` (the time of the plan), `ci_actual` (the real value), `ci_baseline` (the simple rule) and `temp_c`.

Both tables also have the column `is_mock`: `True` for invented data, `False` for real data.

**`config/sites.csv`** - a small file that we commit. One row for each site: `zone, city, lat, lon, base_pue, fleet_age_years, capacity_kw`.

**Functions**

```python
wear(zone, ts, load_kw) -> (wear_eur, wear_kg_co2e)

rank(job, weights) -> DataFrame
# columns: zone, start_ts, cost_eur, co2_kg, wear_eur, wear_kg_co2e, score
```

---

## Part A: Quick tasks

A person, with or without an AI helper, can do each task in 30 to 90 minutes.
Start with these now. To take a task, follow [SETUP.md](SETUP.md), Part 2.
Each task is also an issue on the Kanban board, after the repo owner does the steps in [AI_AGENTS.md](AI_AGENTS.md).

| ID | Task | Done when | Needs |
|---|---|---|---|
| Q1 | **Make the project skeleton.** Add the folders `src/`, `tests/` and `config/`. Scripts make the `data/` folder when they run; Git ignores it. Add `requirements.txt` (pandas, pyarrow, requests, lightgbm, scikit-learn, streamlit, plotly). Do this first and merge it at once. | Each person can run `pip install -r requirements.txt` without an error. | - |
| Q2 | **Write the shared formats as code.** Make `src/contracts.py` with the column names and empty versions of `wear()` and `rank()`. | Other files can import the names from one place. | Q1 |
| Q3 | **Make a mock data generator.** A script that writes `grid.parquet` and `forecast.parquet` with invented values for 30 days and 5 zones. Add a column `is_mock = True`. | The script runs and the files have the correct columns. | Q2 |
| Q4 | **Check the Rebase API.** Get the free API key (240 requests per minute). Fetch one day of day-ahead prices for `DE-LU`. Then check which data exists for each of the five zones: price, and generation by fuel type. Ask the Rebase team on site if something is not clear. | `docs/DATA_NOTES.md` has a table: zone, price yes/no, generation yes/no, and one example request that works. | - |
| Q5 | **Make the site table.** Write `config/sites.csv` by hand. Use the real latitude and longitude of each city. Invent sensible values for PUE (1.15 to 1.45), fleet age (1 to 6 years) and capacity. | The file exists, and a comment in the pull request says which columns are assumptions. | - |
| Q6 | **Make the emission factor table.** A small file `config/emission_factors.csv`: fuel type, gram CO2e per kWh, source. Use the IPCC AR5 life-cycle median values (for example coal 820, gas 490, solar 48, hydro 24, nuclear 12, wind 11). Check each value against the source. | The CSV has one row for each fuel type that the Rebase API returns. | Q4 helps |
| Q7 | **Fetch the temperature.** A script that gets hourly temperature for the five cities from the Open-Meteo archive API. No API key is necessary. | The script returns a table with `ts, zone, temp_c`. | Q5 |
| Q8 | **Make the app skeleton.** A Streamlit app with inputs (power in kW, duration, deadline), three sliders and a results table. It uses the mock data. | `streamlit run app.py` shows a ranked table. | Q3, Q9 |
| Q9 | **Make ranker version 0.** For each site and start hour, compute cost and CO2. Scale each factor to the range 0 to 1. Multiply by the slider weights and add. Use a fixed number for wear for now. | `rank()` returns a sorted table from mock data. | Q3 |
| Q10 | **Get the Titan GPU data.** Download the folder `data/` from https://github.com/olcf/TitanGPULife (the files are small). Load `gc_summary_loc.csv` with pandas. It has one row for each GPU. | A script prints about 30,200 GPUs, about 100,900 GPU-years (the sum of the column `years`) and about 5,100 failed GPUs (the column `dead`). | - |
| Q11 | **Make the baseline forecast.** "The value at this hour tomorrow = the value at this hour today." Also write a function for the mean absolute error. | We have a number that the ML forecast must beat. It is also the backup if the ML forecast is not ready. | Q3 |
| Q12 | **Start the pitch.** One page: the problem, our idea, the table "real and assumed". Find a real source for the embodied carbon number. | `docs/PITCH.md` exists. | - |
| Q13 | **Read the submission rules.** What do we hand in? How long is the video? When is the deadline? | The answers are at the top of `docs/PITCH.md`. | - |

### Who starts with what

| Person | First tasks, in order |
|---|---|
| Person 1 | Q1, then Q2, then Q3, then Q9 |
| Person 2 | Q4, then Q6, then Q7, then Q11 |
| Person 3 | Q13, then Q10, then Q5, then Q12, then Q8 |

---

## Part B: Long jobs

These jobs are large or have open questions. Give them to the AI agents. Use the strongest model that you have.
Each job goes through four stages. [AI_AGENTS.md](AI_AGENTS.md) explains them.

1. **Research.** An agent writes its findings and a build plan in `docs/research/`.
2. **Verify.** A second agent checks the research against its sources.
3. **Build.** A third agent writes the code on a branch.
4. **Review.** A fourth agent runs the code and looks for errors. Then a pull request opens, and a person merges it.

To start a job, type this in Claude Code (change the job ID):

```
/job L2
```

Start **L2** and **L1** now. Their research stage does not need the quick tasks.

### L1. Real grid data and carbon intensity

- **Goal:** `data/grid.parquet` with real data for 60 to 90 days and five zones.
- **Research first:**
  - How does the Rebase Grid API name its data series? How do we request a date range?
  - How do we stay below the request limit? (Save each response to disk. Never fetch the same data twice.)
  - How do we handle zones with 15-minute data and zones with hourly data?
  - What do we do with hours that have no data?
- **Build:** a fetch script with a disk cache. A function that computes `ci_g_kwh` = the sum of (generation of each fuel x its emission factor) divided by the total generation.
- **Known limit:** this method ignores imported electricity. Say this in the pitch.
- **Done when:** the file has no gaps, all times are in UTC, and a plot of one week looks sensible for each zone.
- **Needs:** Q4, Q6, Q7.

### L2. Wear model

This is the part of the project with the most risk. Start it first.

- **Goal:** the function `wear(zone, ts, load_kw)` that returns a cost in EUR and in kg CO2e.
- **Start from:** [research/wear-sources.md](research/wear-sources.md). It lists the sources that are checked, and what they do not show.
- **The idea:**
  1. Fit a survival model on the Titan data: the chance that a GPU fails, from its age, its batch (`old` or `new`) and its position in the cabinet (`cage`). The position is our stand-in for heat: the study found that GPUs far from the cool air fail more often.
  2. Give each site a GPU fleet with an age (our assumption). Use the real outside temperature and our cooling assumption to say how hot each site runs.
  3. Each job hour uses a part of the remaining life of the GPUs. It uses more at a hot site and at high load. Multiply the used part by the price of a new GPU (EUR) and by the CO2 to make a new GPU (kg CO2e). Keep EUR and kg CO2e as two separate numbers.
- **Research first:**
  - **How large is the difference in failure risk between the cabinet positions?** Calculate it from the data. The repo has R and Python code that does this.
  - After 2016, most Titan failures came from one defect (corrosion) in GPUs from 2012. Is the data still a fair model for modern GPUs? How do we say this honestly in the pitch?
  - The data cannot give a formula from degrees to wear. Select one from published research (for example the Arrhenius model) and mark it clearly as an assumption.
  - What is a sensible value for the price and the embodied CO2 of one GPU? Give sources.
  - Backup plan: a model that uses only the age of the GPU.
- **Decision point:** the research must end with a question for a person: the main plan or a backup plan? The pipeline stops there and waits for the answer. Answer it at hour 6 at the latest.
- **Done when:** `wear()` returns different, sensible values for a hot old site and a cool new site, and the research note says which parts are real data and which are assumptions.
- **Needs:** Q10 for the build phase. Nothing for the research phase.

### L3. Forecast model

- **Goal:** `data/forecast.parquet` with a forecast of price and carbon intensity for the next 24 hours, for each zone.
- **Research first:**
  - Which inputs are known at the time of the forecast? (Values from the past, the hour, the weekday, and the generation forecasts from Rebase.)
  - How do we make sure that the model does not see the future during training? (This error is called "leakage". It makes the results look better than they are.)
- **Build:** one LightGBM model for price and one for carbon. Test them on days that the model did not see.
- **Done when:** the error is lower than the Q11 baseline on the test days, and the pull request shows both numbers. If the model does not beat the baseline, we say so and use the baseline.
- **Needs:** L1, Q11.

### L4. Decision engine and 30-day replay

- **Goal:** the final `rank()` function, and the numbers for the pitch.
- **Build:**
  - Replace the fixed wear number in ranker version 0 with the real `wear()`.
  - Give each site a capacity limit. Without a limit, wear never matters and our story does not work.
  - Replay 30 days of invented customer jobs with four strategies: (1) always Frankfurt, (2) lowest price, (3) lowest carbon, (4) our 3-factor router.
  - Make a table of the total cost, total CO2 and total wear for each strategy.
- **Research first:** how do we make a fair set of invented jobs? How do we set the capacity limits so that they are realistic?
- **Check early:** by hour 10, run the replay on mock data. If the four strategies give almost the same result, the demo has no story. Tell the team at once.
- **Done when:** one command makes the results table and one chart.
- **Needs:** Q9, then L1, L2 and L3. It can start on mock data.

### L5. Final app and demo

- **Goal:** the app runs on real data and is ready for the video.
- **Build:** a card for the best site with one sentence that explains the reason, a chart of the trade-off between the three factors, a timeline of the next 24 hours, and the results of the replay.
- **Done when:** a person who does not know the project can use the app and understand the result in two minutes.
- **Needs:** Q8, L4.

### L6. Batch scheduler for GPU jobs

Added after the first plan. It does not change the ranker, the replay or the app.

- **Goal:** group small GPU jobs into batches of 1, 2, 4 or 8. Send each batch, or each multi-GPU job, to one site, one server and one start hour. Never break a deadline.
- **Build:**
  - `src/cluster.py`: which GPU of which server is reserved in which hour.
  - `src/scheduler.py`: the hard rules (deadline, no move after the start, one server for each unit), Best-Fit, the rule that picks the batch size, and a comparison with simple policies.
  - `src/batch_model.py`: a LightGBM model that picks the batch size. It learns from a planner that sees the real future. The test is on days that the model did not see.
- **Done when:** one command makes the results table, no job is late in any policy, and the report says if the model beats the rule. If it does not, we say so and use the rule.
- **What is invented:** the jobs, the servers, the power of a server and the start-up energy of a batch. See [research/L6.md](research/L6.md).
- **Needs:** L1, L3.

### If you do not use Claude Code

Copy this text into your AI tool. Change the job ID.

```
Read docs/PLAN.md. You work on job L2 only.

Phase 1: Do the "Research first" items. Write your findings and a build plan
in docs/research/L2.md. Say clearly what you checked and what you did not check.
Do not invent data. Stop when the file is written, and wait.

Phase 2 (only after I say "go"): Build the plan on a branch named l2-wear.
Use the shared formats in docs/PLAN.md. Open a pull request when it works.
```

---

## Timeline

| Hour | Goal |
|---|---|
| 0 to 1 | Agree on the decisions. All three people do the setup. Q1 is merged. The owner makes the issues and the board. `/job L2` and `/job L1` start. |
| 1 to 6 | Quick tasks. The app runs on mock data. |
| 6 | **Decision point:** answer the L2 research question and select the wear plan. |
| 8 | **First join:** real grid data goes through the ranker and the app. |
| 8 to 16 | L3, L4 and L5 are built. |
| 10 | **Check:** do the four strategies give different results? |
| 16 | **Stop adding features.** From now on, only fix errors. |
| 16 to 20 | Final numbers. Fix errors. |
| 20 to 24 | Video, pitch and README. |

## Do not build these, unless we are ahead of the timeline

- A map of Europe. A table or a bar chart shows the same thing.
- Explanations written by an LLM. One sentence from a template is enough.
- A sixth site.
- More datasets for the wear model.
