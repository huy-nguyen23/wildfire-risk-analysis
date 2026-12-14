import argparse
import gc
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src")) 

import pandas as pd 
import config 
import pipeline
from analysis import descriptive as ds,regional as rg,risk_score as rs 
from features import dataset_build
from visualization import interactive as iv 

log=logging.getLogger("build_app_data")

APP_DIR = config.DATA_DIR / "app"

APP_FILES = {
    "cells": APP_DIR / "cells.parquet",                    # one row per grid cell
    "monthly_country": APP_DIR / "monthly_country.parquet",  # one row per country, year, month
    "cell_month": APP_DIR / "cell_month.parquet",          # one row per cell, year, month (hotspots + risk score)
}

SCORE_COLUMNS = ["grid_id", "month", "fire", "temp_max_c", "rainfall_7d_mm", "soil_moisture", "wind_speed_kmh", "forest_pct", "land_cover_dominant"]

def save(table,name):
    path = APP_FILES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    log.info("    saved %s: %s rows, %.1f MB", path.name, f"{len(table):,}", path.stat().st_size / (1024 * 1024))

def score_by_cell_month(year):
    table = dataset_build.load_analysis_dataset(years=[year], columns=SCORE_COLUMNS)
    table = rs.add_risk_score(table)
    table["high_day"] = (table["risk_score"] >= 5).astype("int64")
    result = table.groupby(["grid_id", "month"]).agg(
        mean_score=("risk_score", "mean"),
        high_days=("high_day", "sum"),
        days=("risk_score", "count"),
    ).reset_index()
    result["year"] = year
    result["mean_score"] = result["mean_score"].round(2)
    del table
    gc.collect()
    return result
    
def build_app_data():
    cells = rg.build_country_cells(verbose=False)
    cells = cells[["grid_id", "latitude", "country", "land_cover_dominant", "forest_pct", "grassland_pct", "cropland_pct", "area_km2"]].copy()
    lon = []
    for grid_id in cells["grid_id"]:
        lon.append(float(grid_id.split("_")[1]))
    cells["longitude"] = lon
    save(cells, "cells")

    totals = ds.monthly_fire_totals(verbose=False)
    save(iv.monthly_by_country(totals, cells), "monthly_country")

    pieces = []
    for year in config.PROCESSING_YEARS:
        start = time.time()
        pieces.append(score_by_cell_month(year))
        log.info("    risk score %d: done in %.1f s", year, time.time() - start)
    scores = pd.concat(pieces, ignore_index=True)

    cell_month = scores.merge(totals, on=["grid_id", "year", "month"], how="left")
    cell_month["hotspots"] = cell_month["hotspots"].fillna(0).astype("int64")
    cell_month["fire_days"] = cell_month["fire_days"].fillna(0).astype("int64")
    # keep only cells in the study area (the same cells as cells.parquet)
    cell_month = cell_month[cell_month["grid_id"].isin(cells["grid_id"])]
    columns = ["grid_id", "year", "month", "hotspots", "fire_days", "mean_score", "high_days", "days"]
    save(cell_month[columns].sort_values(["year", "month", "grid_id"]).reset_index(drop=True), "cell_month")
    
def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the small data files that the Streamlit app reads (data/app/).")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    pipeline.setup_logging(level=args.log_level, name="app_data")

    start = time.time()
    log.info("building app data in %s", APP_DIR)
    try:
        build_app_data()
    except FileNotFoundError as error:
        log.error("FAILED - %s", error)
        return 1
    log.info("done in %.1f s", time.time() - start)
    return 0

if __name__ == "__main__":
    sys.exit(main())