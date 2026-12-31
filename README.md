# Wildfire Risk Analysis in Southeast Asia

**Where and when do wildfires happen in mainland Southeast Asia, and can weather and land cover tell us
which places are at risk on a given day?**

This project combines three Earth-observation sources (NASA satellite fire detections, Copernicus weather
reanalysis and ESA land cover) into one table of **35.9 million grid-cell days** for Thailand, Vietnam, Laos,
Cambodia and Myanmar, 2020-2025. On that table it builds a transparent rule-based **Fire Risk Score**, a
**logistic regression model**, risk maps, and an interactive **web app**.

**Live app:** _(link added after deployment)_

![Summary dashboard](figures/dashboard.png)

## Key findings

1. **Total size hides the real picture.** Myanmar has the most hotspots (339k per year), but Cambodia burns the
   most for its area: 770 hotspots per 1,000 km² per year, almost 5 times Vietnam (159).
2. **Fire is strongly seasonal.** 93% of all hotspots fall in January-April, the dry season; March alone has 37%.
3. **Weather and fire history explain a lot, but not everything.** On unseen years (2024-2025) the model catches 69% of fire days while raising alerts on 16% of cell-days. A five-rule score anyone can check by hand is not far behind: it catches 67%, with alerts on 19% of cell-days.
4. **One model does not fit every country.** The same model catches 83% of fires in Cambodia and 77% in Myanmar but
   only 30% in Vietnam, where many fires happen after rain or outside the dry season.
5. **Where it burned before, it burns again.** In the 2025 dry season, the 20% of grid cells with the most past
   fires had 48% of all fire days, against 31% for the 20% with the riskiest weather. This is why the model
   also gets each cell's fire history, which improves its ranking of risky cell-days.

## Data

| Source | What it gives | Resolution | Access |
|---|---|---|---|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) (VIIRS S-NPP, standard processing) | active fire detections (hotspots) | 375 m, twice a day | free API key |
| [Copernicus ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) | temperature, rainfall, wind, soil moisture | ~9 km, hourly | free CDS account |
| [ESA WorldCover](https://esa-worldcover.org/) (2020, 2021) | land cover classes | 10 m | public |

Only vegetation fires are kept: FIRMS also flags static industrial heat sources (cement plants, gas flares),
which burn all year and would make an industrial town look like a wildfire hotspot.
Every field is described in the [data dictionary](docs/data_dictionary.md), and the checks on the merged table
in the [data quality report](docs/data_quality_report.md).

## Method

```
FIRMS hotspots ─┐
ERA5-Land weather ─┼─► 0.1° grid × day ─► analysis table ─► Fire Risk Score ─► risk maps
WorldCover land ─┘     (16,383 cells,      (35.9 M rows,     logistic model     dashboard
                        2,192 days)         4.6% with fire)                      web app
```

- **One common grid.** Each source is moved onto the same 0.1° grid (about 11 km) and the same UTC day. A
  cell-day has `fire = 1` if at least one hotspot was detected there. Weather is turned into fire-relevant
  features: daily maximum temperature, rainfall over the last 7 days, number of dry days in a row, wind speed and
  soil moisture. Land cover gives the share of forest, grassland and cropland in each cell.
- **Training sample.** All fire cell-days plus three times as many non-fire cell-days. Non-fire days right next
  to a fire (one cell and one day around it) are left out, so the model learns from clear examples.
- **Fire Risk Score (0-7 points).** Five rules taken from the descriptive analysis: hot day (≥ 30 °C: 1 point,
  ≥ 34 °C: 2), little rain in the last week (≤ 20 mm: 1, ≤ 2 mm: 2), dry soil, moderate wind (3-9 km/h), and
  mixed forest or grassland. 3+ points = Medium, 5+ = High. The rules and levels were designed on 2020-2023 only.
- **Machine learning.** A logistic regression on the same weather and land-cover features plus the cell's
  **fire history** (its number of fire days in the previous year, already known on 1 January), compared with a
  decision tree. The data is split **by time**: trained on 2021-2022 (2020 has no previous year in the data),
  alert thresholds chosen on 2023, tested on 2024-2025. This mimics real use: the model only ever sees the past
  and is judged on seasons that come after it.

## Results on 2024-2025 (never used for training)

Tested on a random 5% of all cell-days, with the real fire rate of 4.3%.

| Method | Alerts on | Recall (fires caught) | Precision (alerts correct) | F1 | Ranking quality (ROC AUC) |
|---|---|---|---|---|---|
| Fire Risk Score: High (5+ points) | 18.8% of cell-days | 0.67 | 0.16 | 0.25 | 0.842 |
| **Logistic regression with fire history (used in the app)** | 15.5% | 0.69 | 0.19 | 0.30 | 0.882 |
| Logistic regression, weather and land cover only | 14.4% | 0.61 | 0.18 | 0.28 | 0.866 |
| Decision tree (depth 6), weather and land cover only | 9.2% | 0.47 | 0.22 | 0.30 | 0.865 |

The alert thresholds of the logistic models and the tree are the ones with the best F1 on 2023. The two models
without fire history are trained on 2020-2022.

On a balanced test set (25% fire) the weather and land-cover model would get a ROC AUC of 0.929 instead of 0.866,
which looks better but does not reflect how rare fire days really are. That is why every number above is measured on cell-days drawn at random.

The web app uses the logistic regression because each input's effect can be shown, and it is stored as a small
JSON file (means, standard deviations and weights). The app computes the probability with plain Python, without
scikit-learn, and the result was checked against scikit-learn (difference below 0.00001).

| ![Risk map](figures/risk_map_day.png) | ![Model by country](figures/model_by_country.png) |
|---|---|
| Risk level of every grid cell on 15 March 2025, from the rules (left) and the model (right), with that day's hotspots | The weather and land-cover model (without fire history) in each country |

## The web app

The [Streamlit](https://streamlit.io/) app has four pages:

- **Hotspots**: map, trend and fire season, filtered by country, year and month.
- **Fire Risk Score**: risk map next to the real hotspots, and how often each risk level really burned.
- **Try the model**: set the weather, land cover and fire history of a cell, see the model's risk level, the Fire Risk Score next to it,
  and which inputs push the risk up or down. Warns about inputs that do not fit together or that the model
  has rarely seen.
- **Data sources**: where each number comes from.

It reads only the small files in `data/app/` (about 5 MB), so it starts fast and needs no API key.

## Run it yourself

```bash
git clone https://github.com/huy-nguyen23/wildfire-risk-analysis.git
cd wildfire-risk-analysis
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
.venv/bin/streamlit run app.py
```

Rebuilding everything from the raw data needs free API keys and a few GB of downloads:
see **[docs/SETUP.md](docs/SETUP.md)** for both ways, step by step.

## Repository

```
app.py, app_pages/        Streamlit web app
src/                      all project code, imported by the scripts, notebooks and app
  downloaders/            FIRMS, ERA5-Land and WorldCover downloads
  cleaners/, joins/       cleaning and putting the three sources on one grid
  features/               analysis table and training sample
  analysis/               descriptive statistics, weather vs fire, Fire Risk Score, country comparison
  models/                 baseline models, evaluation, model file for the app
  visualization/          charts, maps and dashboard
scripts/                  command-line steps: download_all, build_dataset, train_model, build_app_data, make_charts
notebooks/                step-by-step exploration and analysis, with outputs
figures/                  main figures (PNG)
docs/                     setup guide, data dictionary, data quality report
data/app/                 small files read by the web app (the full data is built locally)
```

## Limitations

- **Not an official warning system.** These are research estimates from historical data.
- **Hotspots are not burned area.** A satellite sees a fire only when it passes over and the sky is clear;
  small or short fires, and fires under clouds or thick smoke, are missed.
- **The model over-estimates the chance of fire** (8.0% on average against 4.3% in reality), mainly because
  non-fire days next to fires were left out of training. The risk *ranking* is still useful; the exact percentage
  should be read with care.
- **Vietnam is predicted poorly** (recall 0.30): its fires follow different patterns from the dry-season burning
  that dominates the region.
- **Fire history is only last year's count.** It tells the model where fires are usual, not who lights them or
  why; a cell that starts burning for the first time gets no help from it.
- **Only five countries.** The rest of Southeast Asia (Indonesia, Malaysia, the Philippines, ...) has a different
  climate and fire season and is not covered.

## Data credits

- NASA FIRMS: VIIRS 375 m active fire product, NASA LANCE / FIRMS.
- Copernicus Climate Change Service: ERA5-Land hourly data (Muñoz Sabater, 2019).
- ESA WorldCover 10 m 2020 v100 and 2021 v200 (Zanaga et al.), CC BY 4.0.
- Country borders: Natural Earth.