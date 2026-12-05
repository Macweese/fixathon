# Data notes

What we checked about the data, and what you must know before you use it.
Checked on 2026-12-04 with real requests.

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
