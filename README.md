# WanderWays Demand Forecasting

**The problem.** WanderWays sells guided tour packages. Bookings swing with the season, the day of the week and public holidays, so staffing, vehicles and hotel blocks are often over- or under-booked. This project builds a daily **demand forecast per tour package** so the operations team can plan capacity ahead of time.

This repo currently covers the **data** stage (a synthetic dataset and a first look). Models, API and model card are scaffolded below and will be filled in as the project grows.

![Northern Trek](figures/northern_trek.png)
![Beach Getaway](figures/beach_getaway.png)
![City Culture Tour](figures/city_culture_tour.png)

## Contents

- [Data](#data)
- [Models](#models)
- [API](#api)
- [Model card](#model-card)

## Repository layout

```
├── generate_data.py               # simulates daily bookings and writes the CSV
├── data/bookings.csv              # generated dataset (2 years x 3 packages)
├── notebooks/01_first_look.ipynb  # date range, missing days, summary stats, charts
├── notebooks/02_baseline_vs_tuned_model.ipynb  # baselines, rolling validation, tuned model
├── forecasting.py                 # features, baselines, time-aware CV, tuning
├── results/                       # metrics, CV folds, tuning search, best params
├── figures/                       # line charts shown above (saved by the notebook)
├── docs/first_look.html           # the notebook as a ready-to-open HTML page
└── requirements.txt
```

## Data

### Run it

```bash
git clone https://github.com/<your-username>/wanderways-demand-forecasting.git
cd wanderways-demand-forecasting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py          # writes data/bookings.csv
jupyter notebook notebooks/01_first_look.ipynb
```

Generator options:

| Flag      | Default             | Meaning                                |
|-----------|---------------------|----------------------------------------|
| `--start` | `2023-01-01`        | first date                             |
| `--days`  | `730`               | number of days (730 = 2 years)         |
| `--seed`  | `42`                | random seed (same seed, same data)     |
| `--out`   | `data/bookings.csv` | output path                            |

### Data dictionary (`data/bookings.csv`)

One row per date and package: 730 days x 3 packages = 2,190 rows.

| Column         | Type   | Meaning                                                                 |
|----------------|--------|-------------------------------------------------------------------------|
| `date`         | date   | Calendar day (`YYYY-MM-DD`)                                             |
| `package`      | string | `Northern Trek`, `Beach Getaway` or `City Culture Tour`                 |
| `bookings`     | int    | Bookings made that day (the target to forecast)                         |
| `day_of_week`  | string | Monday to Sunday                                                        |
| `is_weekend`   | 0/1    | 1 on Saturday and Sunday                                                |
| `is_holiday`   | 0/1    | 1 from 1 day before to 2 days after a listed holiday                    |
| `holiday_name` | string | Holiday name for that window, empty otherwise                           |

### How the data is simulated

`expected = base x seasonality x trend x weekend_lift x holiday_lift x noise`, then `bookings ~ Poisson(expected)`.

- **Seasonality:** yearly cosine, with a different peak per package (trek and beach in summer, city tours in autumn).
- **Weekday effect:** multiplicative lift on Saturday and Sunday, strongest for Beach Getaway.
- **Holidays:** New Year, both Eids, Independence Day (14 Aug), Christmas (edit the `HOLIDAYS` dict).
- **Noise:** log-normal multiplicative noise plus Poisson count noise.

The data is **synthetic**. All parameters are assumptions, not real WanderWays numbers; tune them in `PACKAGES` inside `generate_data.py`.

### First look findings

Checks in the notebook: 730 days per package, no missing days, no duplicates. Beach Getaway has the largest weekend lift, City Culture Tour has the flattest seasonality, and all three grow mildly over the two years.

## Models

**Question:** can a tuned model beat a sensible, simple baseline when validated the way forecasting really works?

**Setup** (see `forecasting.py` and `notebooks/02_baseline_vs_tuned_model.ipynb`)

- **Horizon:** 14 days. At the forecast origin we know bookings up to day *t-14* plus the calendar (weekday, holidays). All lag features are at least 14 days old, so nothing from the future leaks in.
- **Final test:** the last 90 days, touched once at the end.
- **Time-aware validation:** 4 rolling-origin (expanding window) folds of 60 days each, cut **by date**, on the data before the test window. No random shuffling.
- **Baselines** (use only what is known at the origin): flat 28-day mean, seasonal naive (same weekday 2 weeks ago), and the average of the last 4 same weekdays. The strongest by validation score is the one to beat.
- **Model:** scikit-learn `HistGradientBoostingRegressor` with Poisson loss (counts), calendar + lag features, tuned by random search (25 settings) scored on the validation folds only.
- **Metrics:** MAE (main), RMSE and WAPE. MAPE is avoided because daily counts can be small.

```bash
python forecasting.py    # writes results/ and figures/
```

**Results** (lower is better)

| Model | Validation MAE (mean ± std) | Test MAE | Test WAPE |
|---|---|---|---|
| Flat mean (last 28 days) | 7.44 ± 1.04 | 7.29 | 27.6% |
| Seasonal naive (same weekday, 2 wks ago) | 8.72 ± 1.29 | 7.69 | 29.1% |
| **Weekday average (last 4 same weekdays)**, best baseline | 7.16 ± 0.94 | 6.97 | 26.4% |
| Gradient boosting, default settings | 6.33 ± 0.83 | 5.70 | 21.6% |
| **Gradient boosting, tuned** | **5.86 ± 0.81** | **5.42** | **20.5%** |

The tuned model beats the best baseline by **18% on validation and 22% on the untouched test window**, and wins in **4 of 4** validation folds. It improves all three packages on the test window (largest gain for Northern Trek, smallest for City Culture Tour).

![Test forecasts](figures/test_forecast.png)

**Honest notes**

- Most of the gain comes from using calendar and lag features with a model; tuning adds a smaller extra step (default 5.70, tuned 5.42 test MAE).
- The best settings are at the simple end of the search grid (shallow trees, few iterations), as expected for small, noisy data.
- Bookings are simulated Poisson counts plus noise, so a lot of error is irreducible (rough back-of-envelope floor: MAE around 4).
- The data is synthetic. These results show the method is sound, not how it will do on real WanderWays data.

## API

*Planned.* A small service (for example FastAPI) with a `/forecast` endpoint: input package and horizon in days, output predicted daily bookings.

## Model card

*To be completed once a model is trained.*

| Item               | Notes |
|--------------------|-------|
| Intended use       | Short-term capacity planning per tour package |
| Training data      | Synthetic daily bookings (see Data) |
| Metrics            | TBD |
| Limitations        | Trained on simulated data; real demand drivers (price, weather, promotions) are not modelled |
| Ethical considerations | No personal data is used |
