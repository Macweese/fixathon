# Data notes

What we checked about the data, and what you must know before you use it.
Checked on 2026-12-04 with real requests.

## The data of the router (new design)

Checked on 2026-12-05. The sections after this one are from the first design. They are still true for the hourly grid table and the forecast.

### The slot table

Make it with:

```bash
python -m src.build_grid --slots
```

- One row for each 15-minute slot and zone: 30 days (4 November to 3 December 2026) x 96 slots x 8 zones = 23,040 rows.
- The zones: `SE-SE1` (Lulea), `SE-SE2` (Sundsvall), `SE-SE3` (Stockholm), `SE-SE4` (Malmo), `NO-NO1` (Oslo), `FI` (Helsinki), `DE-LU` (Frankfurt), `PL` (Warsaw).
- The price has 15-minute values at the source. The carbon intensity and the temperature are hourly. We repeat them over the four slots of the hour.
- Gaps at the source are filled, and the row gets `filled = True`. A gap of up to 3 hours is filled from the values next to it. A longer gap gets the value of the same time one day earlier.
- Filled rows: the `DE-LU` price for 96 slots (20 November 23:00 to 21 November 22:45 UTC), and the `SE-SE4` carbon intensity for 24 slots. The demo week (23 to 29 November) has no filled row.

Mean values in the demo week:

| Zone | Price (EUR/MWh) | Carbon (g CO2e/kWh) | Temperature (C) |
|---|---|---|---|
| `SE-SE1` | 95 | 23 | -7.5 |
| `SE-SE2` | 94 | 25 | -6.8 |
| `SE-SE3` | 196 | 46 | -0.7 |
| `SE-SE4` | 241 | 117 | 0.9 |
| `NO-NO1` | 231 | 27 | -3.0 |
| `FI` | 124 | 87 | -0.7 |
| `DE-LU` | 245 | 387 | -0.9 |
| `PL` | 242 | 590 | -0.8 |

Things to know:

1. **The week was cold and the prices were high.** The 30-day mean of `SE-SE1` is 50 EUR/MWh. On 26 November it was above 300 EUR/MWh for some hours. These are the values of the source. We did not check them against a second source.
2. **`SE-SE4` is not as clean as the other Swedish zones in our numbers** (117 against 23 to 46). The reason that we found is the fuel type `other`, which we count with 258 g/kWh (the life-cycle value of Electricity Maps for Sweden). DESIGN.md names 17.4 for `SE-SE4`. We think that value counts direct emissions only. Do not say "all Nordic zones are clean" without this note.
3. **The prices in DESIGN.md are from another week** (week 13 of 2026). Use the numbers of this page in the pitch.
4. The Rebase API answers have a text field that asks the reader to sign up for a key. We did not sign up. The data works without a key at 20 requests per minute.

### The jobs

Make them with `python -m src.jobs`. The first run downloads about 500 MB.

- Source: Alibaba cluster trace `cluster-trace-gpu-v2020` (https://github.com/alibaba/clusterdata). The licence in its folder is Creative Commons Attribution 4.0. The paper: Weng and others, "MLaaS in the Wild", NSDI 2022.
- The trace has 1,055,501 jobs. 1,017,904 asked for a GPU.
- We keep a job if it ended normally, ran for 15 minutes to 24 hours, asked for at most 8 GPUs, and names one known GPU type (T4, P100, V100 or V100M32). 85,099 jobs are left. The largest group that we drop is the GPU type `MISC` (old cards with no known speed).
- We take one week of the trace, Monday to Sunday: 9,046 jobs of 306 users. The weekday and the time of day are real in Shanghai time. We keep the clock time and read it as UTC. The dates of the trace are fake, so we move the week to 23 to 29 November 2026.
- Real: the number of GPUs, the runtime, the arrival time, the user, the GPU type. Derived with our rule: the GPU memory (the trace has a sensor value for each instance, not for each card). A share of a GPU is rounded up to a whole GPU. This adds 4 % GPU hours.
- Assumed: the class of a job (40 % training, 20 % fine-tuning, 30 % batch inference, 10 % online inference, drawn with a fixed seed), the number format, the deadline, the home site, and which users must stay at home (10 %).
- The work of a job is its real runtime x the speed of its real card for its assumed class. The week is 6,384 H100 GPU-hours. If every job were training it would be 4,301, and if every job were inference 9,597.
- 7,472 of the 9,046 jobs ran on T4 or P100 cards. The fleet has no such cards. Every fleet card is faster for training. So these jobs are short on the fleet.
- No job needs the number format `bf16`, so that rule never decides a placement.

### The GPU cards and the fleet

Make the tables with `python -m src.fleet`.

- `config/gpu_specs.csv`: power limit (TDP), memory, speed. Source: the Epoch AI hardware table (https://epoch.ai/data/ml_hardware.csv). Training speed = FLOP/s of the card / FLOP/s of the H100. Inference speed follows the memory bandwidth.
- Assumed for every card type: a busy card draws its TDP, and an idle card draws 10 % of it.
- CO2 of making a card: real only for the H100 (NVIDIA: 1,312 kg CO2e for a board with 8 GPUs, so 164 kg for each GPU). The values for the other cards are estimates. DESIGN.md links a paper for them (arXiv 2605.14624). The table is only in version 1 of that paper. The link opens a later version.
- `config/fleet.csv` and `config/router_sites.csv` are invented: 256 cards at 8 sites. Every site is a data center of the same kind with the same 32 cards. The value of a card is a rule (a new price that halves with age), not a market price.
- The share of each group of cards is real. It comes from the machine table of the job trace (`pai_machine_spec.csv`, 30 kB, the SHA-256 value is checked against the README of the trace). The cluster has 1,897 machines. 83 of them have no GPU. The others have 6,742 GPUs:

| Card type in the trace | Machines | GPUs in one machine | GPUs | Share | Our group | Card of today (assumed) | Share at our site |
|---|---|---|---|---|---|---|---|
| V100M32 | 135 | 8 | 1,080 | 16.0 % | newest generation | H100 | 25.0 % (8 of 32) |
| V100 | 104 | 8 | 832 | 12.3 % | newest generation | H100 | |
| P100 | 798 | 2 | 1,596 | 23.7 % | one generation older | A100 | 25.0 % (8 of 32) |
| MISC (older types) | 280 | 8 | 2,240 | 33.2 % | older cards | V100 | 37.5 % (12 of 32) |
| T4 | 497 | 2 | 994 | 14.7 % | small cards | RTX 4090, RTX 3090 | 12.5 % (4 of 32) |

- The groups are our reading of the trace. The trace does not say what MISC is: its README says only that these are older card types. That a fleet of today has the same shares is an assumption. We found no public count of the cards in the GPU fleets of today.
- We tried to find other sources for the mix. A marketplace for idle GPUs (Vast.ai) has a count for each card model, but only with an account. We did not use it.
- The trace cluster is also our number for a real fleet size: 6,742 GPUs = 26.3 times our fleet. The app scales the saving with this number, and says that it is an estimate.
- How busy was the real cluster? We computed this one time from the task table of the trace, with a short script that is not in the repository. For each GPU task that starts in the week of our jobs: the GPUs that the task asked for x its hours. The sum is 540,496 GPU hours. The cluster can give 6,742 x 168 = 1,132,656 GPU hours in a week. So the real cluster was about 48 % busy, counted by what the jobs asked for. This number is too low: 35,168 of the 111,096 tasks of the week have no end time, and we do not count them.
- Our 9,046 jobs asked for 52,794 of these GPU hours. That is 10 % of the week. The other 90 % are jobs that we drop (see "The jobs" above): for example jobs on the GPU type `MISC`, and jobs that did not end normally.
- So the scaled saving is not the saving of the real cluster. It is the saving of a fleet with as many cards as the real cluster, that is as busy as our small fleet. 26.3 copies of our jobs are about 1.39 million GPU hours on the old cards of the trace. That is 2.6 times the GPU hours that we counted for the real cluster in that week. The cards of today are faster, so the large fleet can do this work.
- With the Epoch speeds, an A100 must be in a zone that is about 49 % cheaper than the zone of an H100 to win on electricity for training. For a V100 or an RTX 3090 it is about 75 %. DESIGN.md says 35 %, 64 % and 66 %: those numbers used placeholder speeds.

### The carbon price

- `python -m src.carbon_price` reads the price of an EU allowance from the demo endpoint of OilPriceAPI (code `EU_CARBON_EUR`). It needs no key. It allows 25 requests each day, so we save one answer for each day in `data/cache/`.
- On 2026-12-05 it gave 84.12 EUR/t. If the request fails, the code uses 82.16 EUR/t (19 November 2026) and marks it as a fallback. The app shows which one it used.

### The failure curve

- `python -m src.wear_cost` fits a Weibull curve to the Titan failure table (`config/wear_table.csv`): shape 3.918, scale 7.91 years.
- The fit is rough. For each level of the cabinet alone, the shape is 4.6 to 5.8. The table ends at an age of 6 years.
- The Titan boards had a defect, so this is a bad case. And the Titan age is time in the machine, while we use the curve with full-load hours. We assume that Titan ran at full load.

## Rebase Grid API (task Q4)

- Documentation: https://grid.rebase.energy/docs/v1
- It works without a key at 20 time series per minute. A free key allows 240 requests per minute. Put the key in the environment variable `REBASE_API_KEY`.
- All data that we use comes from the provider `entsoe` (the ENTSO-E Transparency Platform). Name ENTSO-E as the source in the pitch.

| Zone id | City | Day-ahead price | Generation by fuel type | Fuel types |
|---|---|---|---|---|
| `SE-SE3` | Stockholm | yes | yes | 7 |
| `NO-NO1` | Oslo | yes | yes | 8 |
| `FR` | Paris | yes | yes | 13 |
| `DE-LU` | Frankfurt | yes | yes | 17 |
| `PL` | Warsaw | yes | yes | 15 |

Series names:

- Price: `price.day_ahead.day_ahead_auction_price` (EUR/MWh, 15-minute values)
- Generation: `production.realised_output.actual_generation_per_type.<fuel>` (MW)

One request that works:

```bash
curl "https://grid.rebase.energy/api/v1/entities/SE-SE3/timeseries/price.day_ahead.day_ahead_auction_price/values?provider=entsoe&start=2026-12-01T00:00:00Z&end=2026-12-02T00:00:00Z"
```

Rules for zone ids: use the ids of the API (`SE-SE3`, not `SE3`). Do not invent ids.

## The real grid table

Make it with:

```bash
python -m src.build_grid --days 90
```

The first run takes about 4 minutes without a key. Later runs use the saved responses in `data/cache/`.

Result for 2026-09-05 to 2026-12-03 (2,160 hours for each zone):

| Zone | Mean price (EUR/MWh) | Mean carbon (g CO2e/kWh) | Mean temperature (C) | Missing hours |
|---|---|---|---|---|
| `SE-SE3` | 108 | 37 | 7.9 | carbon: 15 (25 October) |
| `NO-NO1` | 155 | 27 | 7.1 | none |
| `FR` | 179 | 48 | 12.8 | price: 24 (21 November) |
| `DE-LU` | 191 | 349 | 10.2 | price: 24 (21 November) |
| `PL` | 192 | 559 | 8.6 | none |

One year of data (for the forecast model):

```bash
python -m src.build_grid --days 365
```

Result for 2025-12-04 to 2026-12-03 (8,760 hours for each zone): mean price 78 (`SE-SE3`), 113 (`NO-NO1`), 100 (`FR`), 124 (`DE-LU`), 133 (`PL`) EUR/MWh. Mean carbon 32, 29, 40, 321, 550 g CO2e/kWh. Missing hours: price 24 for `FR` and `DE-LU`, carbon 28 for `FR` and 15 for `SE-SE3`. No temperature is missing.

The command reads the data up to today. To get the same days as the saved copy in `saved_data/`, give the first day that is not read:

```bash
python -m src.build_grid --days 365 --end 2026-12-04
```

Temperature limit: Open-Meteo has a request limit for each day. When it refuses a request, the script prints a warning and leaves those hours empty. Run the command again on a later day to fill them.

Missing hours stay empty. We do not fill them with a guess. The ranker skips a time window that has an empty hour.

## How we calculate carbon intensity

For each zone and hour:

```
carbon intensity = sum(generation of each fuel x emission factor) / sum(generation)
```

The emission factors are in `config/emission_factors.csv`. Most are the median life-cycle values from the IPCC (AR5, Working Group 3, Annex III, Table A.III.2). We checked them in the IPCC PDF.

### Limits that you must say in the pitch

1. **Imports are ignored.** The value is for the electricity that is made in the zone, not for the electricity that is used there.
2. **Lignite uses the IPCC value for coal (820).** Real lignite is higher. Lignite is 17 % of the German mix and 20 % of the Polish mix in this period, so their real values are higher than ours.
3. **"Other" is not known in detail.** The API has a fuel type named `other` with no details. For most zones it is a small part (0.4 % in Germany, 2.5 % in Poland). We use 700 for it (a fossil mix). Electricity Maps uses the same default value.
   In `SE-SE3`, `other` is 9 % of the mix, so the value matters. For Sweden, Electricity Maps has a value of its own: 258. Their basis is Eurostat data for 2022: 98 % biomass, 2 % oil and peat. We use 258 for `SE-SE3`. `CHECKED` in the files `config/defaults.yaml` and `config/zones/SE-SE3.yaml` of https://github.com/electricitymaps/electricitymaps-contrib
   The first version of our data used 700 for Sweden too. That made the Swedish value two times too high: 78 and not 37.
4. **Storage is not counted** (pumped hydro and batteries). It gives back electricity that was made earlier.
5. **An hour with too little reported generation is left empty** (less than 30 % of the normal total). This means that fuel data is missing for that hour.

## Temperature (task Q7)

- Source: Open-Meteo archive API, `temperature_2m`, hourly, UTC. No key is necessary.
- The coordinates are in `config/sites.csv`.

## Titan GPU data (task Q10)

Get it with:

```bash
python -m src.titan
```

- Source: https://github.com/olcf/TitanGPULife (cite the SC20 paper by Ostrouchov and others).
- We read two files: the table of the study (`gc_summary_loc.csv`, one row for each GPU board) and the raw records (`titan.gpu.history.txt`, when each board was put into the machine).
- 30,207 GPU boards, 100,889 GPU-years, 5,089 failed.
- It has no temperature values.
- The study counts the time from January 2014. Most old boards were put in in 2012. We use the real age of each board. See `docs/research/L2.md`.

Failure rate for each GPU-year, calculated from the data, all ages together:

| Batch | Cage 0 | Cage 1 | Cage 2 |
|---|---|---|---|
| `old` (18,837 GPUs) | 3.4 % | 7.1 % | 11.4 % |
| `new` (11,370 GPUs) | 0.2 % | 0.2 % | 0.3 % |

The position in the cabinet makes a large difference for the old GPUs: more than 3 times from cage 0 to cage 2.
The new GPUs almost never failed. But they are also young: almost all are less than 3.3 years old when the data ends, and the old GPUs started to fail at about 3 years.
So this table does not show the cause. The paper gives the cause: a part on the old boards corroded. The failure rates are a bad case, not a rule for all GPUs.
