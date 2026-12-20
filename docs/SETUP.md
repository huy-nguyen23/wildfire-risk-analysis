# Setup: run the project on a new computer

There are two ways to use this repository:

| I want to... | Steps | Time | API keys |
|---|---|---|---|
| **A. Open the web app** with the data that is already in the repo | 1, 2, 5 | ~5 minutes | not needed |
| **B. Rebuild everything** from the raw satellite and weather data | 1 to 6 | hours to days (downloads) | needed |

Commands are written for a terminal (macOS / Linux / Git Bash on Windows). On Windows PowerShell,
use `.venv\Scripts\python` instead of `.venv/bin/python`.

## 1. Get the code

```bash
git clone <repository URL>
cd wildfire-risk-analysis
```

## 2. Install Python packages

Python **3.12** is needed. The exact package versions are in `requirements.txt`.

With [uv](https://docs.astral.sh/uv/) (recommended, fast):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
```

Or with plain pip:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Saving charts as PNG uses Kaleido, which needs Google Chrome. If `make_charts.py` says Chrome is missing,
run `.venv/bin/plotly_get_chrome` once.

## 3. API keys (only for downloading raw data)

The keys are personal: they go into a file called `.env`, which is listed in `.gitignore`
and is **never** uploaded to GitHub.

```bash
cp .env.example .env
```

Then open `.env` and fill in:

**NASA FIRMS – fire hotspots (`MAP_KEY`)**
1. Go to <https://firms.modaps.eosdis.nasa.gov/api/map_key/>.
2. Enter your e-mail address; the key arrives by e-mail within a few minutes. It is free.
3. Paste it after `MAP_KEY=`. A key allows 5,000 requests every 10 minutes: `--dry-run` (step 4) estimates how long the
   download will take, and requests that fail are retried automatically.

**Copernicus Climate Data Store – ERA5-Land weather (`CDSAPI_KEY`)**
1. Create a free account at <https://cds.climate.copernicus.eu>.
2. Open the [ERA5-Land hourly dataset page](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land),
   go to *Download* and accept the licence at the bottom of the page (without this, every request fails).
3. Open your profile (<https://cds.climate.copernicus.eu/profile>) and copy the **Personal Access Token**.
4. Paste it after `CDSAPI_KEY=`.

**ESA WorldCover – land cover:** no key, the tiles are public.

## 4. Download and build the data (way B only)

Always start with a dry run: it only estimates the size.

```bash
.venv/bin/python scripts/download_all.py --dry-run
.venv/bin/python scripts/download_all.py
.venv/bin/python scripts/build_dataset.py
```

- Raw files go to `data/raw/`, built tables to `data/processed/` (about 3 GB). Both folders are ignored by Git.
- Both scripts can be stopped and started again: finished downloads and finished steps are skipped.
- `build_dataset.py --from weather` redoes one step and every step after it; `--only firms` redoes one step.
- Logs are written to `logs/`.

Then make the files for the web app, the model and the figures:

```bash
.venv/bin/python scripts/build_app_data.py
.venv/bin/python scripts/train_model.py
.venv/bin/python scripts/make_charts.py
```

## 5. Run the web app

```bash
.venv/bin/streamlit run app.py
```

The browser opens at <http://localhost:8501>. The app only reads the small files in `data/app/`
(about 5 MB, included in the repository), so it works right after step 2.

## 6. Notebooks

```bash
.venv/bin/jupyter lab
```

Open the notebooks from the `notebooks/` folder: they import the project code from `src/`.
Notebooks 06 onwards need the built data from step 4.

## 7. Put the app online (Streamlit Community Cloud, free)

The app needs only the code and `data/app/`, so it can run on a free server. No API key is needed.

1. Push the repository to GitHub, **including `data/app/`** (check that the four files are on GitHub).
2. Sign in at <https://share.streamlit.io> with the GitHub account and click **Create app**.
3. Choose the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python **3.12**. Leave *Secrets* empty.
5. Click **Deploy**. The first start installs `requirements.txt` and takes a few minutes.
6. Copy the app's address into the "Live app" line of `README.md`.

Each new push to `main` updates the app. After rebuilding the data, run `scripts/build_app_data.py` and
`scripts/train_model.py` again and push the new `data/app/` files.

## What is and is not in the repository

| In Git | Not in Git (made on your computer) |
|---|---|
| code (`src/`, `scripts/`, `app.py`, `app_pages/`) | `.env` with your API keys |
| notebooks with their outputs | `data/raw/` – downloads (several GB) |
| figures (`figures/*.png`) | `data/processed/` – built tables (~3 GB) |
| app data and model (`data/app/`, ~5 MB) | `figures/*.html`, `logs/`, `.venv/` |

## Common problems

| Message | Fix |
|---|---|
| `MAP_KEY not found` / `CDSAPI_KEY not found` | Step 3: create `.env` and fill in the key. Only the downloader needs it. |
| `... is missing. Run scripts/build_dataset.py first.` | The script needs the built data: run step 4. |
| Kaleido says Plotly is too old, or Chrome is missing | Install the versions in `requirements.txt`; run `plotly_get_chrome`. |
| CDS request fails with a licence error | Accept the ERA5-Land licence (step 3, point 2). |
| The app says `Missing app data` | Run `scripts/build_app_data.py` and `scripts/train_model.py`. |