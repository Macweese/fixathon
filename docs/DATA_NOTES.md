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
| `SE-SE3` | 108 | 78 | 7.9 | carbon: 15 (25 October) |
| `NO-NO1` | 155 | 27 | 7.1 | none |
| `FR` | 179 | 48 | 12.8 | price: 24 (21 November) |
| `DE-LU` | 191 | 349 | 10.2 | price: 24 (21 November) |
| `PL` | 192 | 559 | 8.6 | none |

One year of data (for the forecast model):

```bash
python -m src.build_grid --days 365
```

Result for 2025-12-04 to 2026-12-03 (8,760 hours for each zone): mean price 78 (`SE-SE3`), 113 (`NO-NO1`), 100 (`FR`), 124 (`DE-LU`), 133 (`PL`) EUR/MWh. Mean carbon 63, 29, 40, 321, 550 g CO2e/kWh. Missing hours: price 24 for `FR` and `DE-LU`, carbon 28 for `FR` and 15 for `SE-SE3`.

Temperature limit: Open-Meteo has a request limit for each day. On the build day it refused the one-year request for four of the five sites. For these sites, the temperature is there only from 2026-09-05. The script prints a warning and leaves the older hours empty. Run the command again on a later day to fill them. The forecast and the replay do not need the older temperatures.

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
3. **"Other" is an assumption (700).** The API has a fuel type named `other` with no details. It is 9 % of the mix in `SE-SE3`, and it makes most of the Swedish value: with the biomass value (230) in place of 700, the mean for `SE-SE3` would be about 34 and not 78. If the team learns what "other" is in Sweden, change the row in the CSV file.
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
- One row for each GPU: 30,207 GPUs, 100,889 GPU-years, 5,089 failed.
- It has no temperature values.

Failure rate for each GPU-year, calculated from the data:

| Batch | Cage 0 | Cage 1 | Cage 2 |
|---|---|---|---|
| `old` (18,837 GPUs) | 3.4 % | 7.1 % | 11.4 % |
| `new` (11,370 GPUs) | 0.2 % | 0.2 % | 0.3 % |

The position in the cabinet makes a large difference for the old GPUs: more than 3 times from cage 0 to cage 2.
The new GPUs almost never failed. This shows that most failures of the old GPUs came from a defect of that batch.
