import math
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 
from matplotlib.colors import ListedColormap,LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D 
import plotly.graph_objects as go
import config 
from features import dataset_build,fire_history
from analysis import risk_score
from models import baseline,evaluation
from visualization import hotspot_map

LEVELS = ["Low", "Medium", "High"]

LEVEL_COLOURS = {"Low": "#d9e8f7", "Medium": "#eda100", "High": "#b8302f"}

SHARE_COLOURS = LinearSegmentedColormap.from_list("share", ["#f4f3f0", "#f6b26b", "#eb6834", "#b8302f", "#5c1414"])

INK = "#52514e"

DISCLAIMER = "Risk estimate for a student research project, not an official fire warning."

PANEL_COLUMNS = (["grid_id", "date", "month", "latitude", "longitude", "country", "fire", "land_cover_dominant"] + baseline.FEATURES)

def final_probability(model,table):
    return baseline.fire_probability(model,table,baseline.FINAL_FEATURES)

def train_final_model(verbose=True):
    sample = baseline.load_training_sample(verbose=False)
    parts = baseline.time_split(sample, train_years=baseline.FINAL_TRAIN_YEARS, verbose=False)
    model = baseline.train_logistic(parts["train"], features=baseline.FINAL_FEATURES, use_weights=True)

    valid = baseline.load_natural_sample(years=baseline.VALID_YEARS, verbose=False)
    valid["probability"] = final_probability(model, valid)
    thresholds = [round(step / 100, 2) for step in range(1, 61)]
    high_from = evaluation.best_f1_threshold(valid, "probability", thresholds)
    medium_from = evaluation.threshold_for_recall(valid, "probability", 0.8)

    if verbose:
        print(f"Model levels: Medium from {medium_from:.3f} (catches 80% of 2023 fires), "
              f"High from {high_from:.3f} (best F1 on 2023)")
    return model, round(medium_from, 3), round(high_from, 3)

def load_period(year,months,verbose=True):
    panel = dataset_build.load_analysis_dataset(years=[year], columns=PANEL_COLUMNS)
    panel = panel[panel["month"].isin(months)].reset_index(drop=True)
    panel["year"] = year
    panel = fire_history.add_fire_history(panel, verbose=False)
    if verbose:
        print(f"Loaded {year}, months {months}: {len(panel):,} cell-days, {panel['grid_id'].nunique():,} cells")
    return panel
    
def probability_level(probability,medium_from,high_from):
    level = pd.Series("Low", index=probability.index)
    level[probability >= medium_from] = "Medium"
    level[probability >= high_from] = "High"
    return pd.Categorical(level, categories=LEVELS, ordered=True)
    
def add_levels(panel,model,medium_from,high_from):
    result = risk_score.add_risk_score(panel)
    result["score_level"] = risk_score.risk_level(result["risk_score"])
    result["probability"] = final_probability(model, result)
    result["model_level"] = probability_level(result["probability"], medium_from, high_from)
    return result
    
def one_day(panel,date):
    day = panel[panel["date"] == pd.Timestamp(date)].reset_index(drop=True)
    if len(day) == 0:
        raise ValueError(f"No rows for {date}. Pick a date inside the loaded period.")
    return day
    
def hotspots_on(date,countries=None):
    date = pd.Timestamp(date)
    points = hotspot_map.load_hotspots(years=[date.year], verbose=False)
    points = points[points["date"] == date]
    if countries is not None:
        points = points[points["country"].isin(countries)]
    return points.reset_index(drop=True)
    
def level_check(day,level_column):
    table = day.groupby(level_column, observed=False)["fire"].agg(cells="count", fire_cells="sum")
    table["share_of_cells_pct"] = (table["cells"] / table["cells"].sum() * 100).round(1)
    table["share_of_fire_cells_pct"] = (table["fire_cells"] / table["fire_cells"].sum() * 100).round(1)
    table["fire_rate_pct"] = (table["fire_cells"] / table["cells"] * 100).round(1)
    return table.reset_index().rename(columns={level_column: "level"})

def cell_summary(panel):
    panel = panel.copy()
    panel["score_high"] = (panel["score_level"] == "High").astype("int64")
    panel["model_high"] = (panel["model_level"] == "High").astype("int64")
    cells = panel.groupby("grid_id").agg(
        latitude=("latitude", "first"), longitude=("longitude", "first"), country=("country", "first"),
        days=("fire", "count"), fire_days=("fire", "sum"),
        score_high_pct=("score_high", "mean"), model_high_pct=("model_high", "mean"),
        mean_probability=("probability", "mean"),
    ).reset_index()
    cells["score_high_pct"] = (cells["score_high_pct"] * 100).round(1)
    cells["model_high_pct"] = (cells["model_high_pct"] * 100).round(1)
    return cells
    
def add_history(cells,year,months):
    earlier = []
    for past_year in config.PROCESSING_YEARS:
        if past_year < year:
            earlier.append(past_year)
    from analysis import descriptive
    totals = descriptive.monthly_fire_totals(years=earlier, verbose=False)
    totals = totals[totals["month"].isin(months)]
    history = totals.groupby("grid_id")["fire_days"].sum() / len(earlier)
    result = cells.copy()
    result["past_fire_days_per_year"] = result["grid_id"].map(history).fillna(0).round(2)
    return result, earlier
    
def top_cells_check(cells,risk_column,shares=None):
    if shares is None:
        shares = [5, 10, 20, 30]
    ranked = cells.sort_values(risk_column, ascending=False).reset_index(drop=True)
    total_fire_days = ranked["fire_days"].sum()
    rows = []
    for share in shares:
        n = int(len(ranked) * share / 100)
        cutoff = ranked[risk_column].iloc[n - 1]
        above = ranked[ranked[risk_column] > cutoff]
        tied = ranked[ranked[risk_column] == cutoff]
        fire_days = above["fire_days"].sum() + tied["fire_days"].sum() * (n - len(above)) / len(tied)
        rows.append({
            "riskiest_cells_pct": share,
            "cells": n,
            "share_of_fire_days_pct": round(fire_days / total_fire_days * 100, 1),
        })
    return pd.DataFrame(rows)

def spearman(cells,first,second):
    return round(cells[first].rank().corr(cells[second].rank()), 2)
    
def setup_axes(ax,countries):
    (south, west), (north, east) = hotspot_map.bounds_for(countries)
    hotspot_map.draw_borders(ax, countries)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1 / math.cos(math.radians((south + north) / 2)))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d8d6d0")
    
def to_grid(table,column,size=0.1):
    steps = round(1 / size)
    lat_index = (table["latitude"] * steps).round().astype("int64")
    lon_index = (table["longitude"] * steps).round().astype("int64")
    lat_first, lon_first = lat_index.min(), lon_index.min()
    grid = np.full((lat_index.max() - lat_first + 1, lon_index.max() - lon_first + 1), np.nan)
    grid[lat_index - lat_first, lon_index - lon_first] = table[column].to_numpy(dtype="float64")
    # edges of the cells: half a step on each side of the centres
    lat_edges = (np.arange(grid.shape[0] + 1) + lat_first - 0.5) / steps
    lon_edges = (np.arange(grid.shape[1] + 1) + lon_first - 0.5) / steps
    return lon_edges, lat_edges, grid

def draw_levels(ax,table,level_column):
    numbers = table[["latitude", "longitude"]].copy()
    numbers["level_number"] = pd.Series(table[level_column]).map({"Low": 0, "Medium": 1, "High": 2}).to_numpy()
    lon_edges, lat_edges, grid = to_grid(numbers, "level_number")
    colours = ListedColormap([LEVEL_COLOURS[level] for level in LEVELS])
    ax.pcolormesh(lon_edges, lat_edges, grid, cmap=colours, vmin=-0.5, vmax=2.5)
    
def level_legend(ax,with_hotspots=True):
    handles = []
    for level in LEVELS:
        handles.append(Patch(color=LEVEL_COLOURS[level], label=f"{level} risk"))
    if with_hotspots:
        handles.append(Line2D([], [], marker="o", color="black", linestyle="", markersize=3, label="Hotspot that day"))
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=8)
    
def plot_day_maps(day,hotspots,date,countries,medium_from,high_from):
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.5))
    for ax, column, title in [(axes[0], "score_level", "Fire Risk Score (rules)\nMedium 3-4 points, High 5-7 points"),(axes[1], "model_level", f"Logistic regression\nMedium from {medium_from:.0%}, High from {high_from:.0%} predicted chance")]:
        setup_axes(ax, countries)
        draw_levels(ax, day, column)
        ax.scatter(hotspots["longitude"], hotspots["latitude"], s=1.5, color="black", linewidths=0)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        level_legend(ax)

    caught = level_check(day, "score_level")
    high = caught[caught["level"] == "High"].iloc[0]
    fig.suptitle(f"Fire risk on {pd.Timestamp(date).date()}: High cells hold {high['share_of_fire_cells_pct']:.0f}% "
                 f"of the cells that burned, on {high['share_of_cells_pct']:.0f}% of the area (Fire Risk Score)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=8, color=INK)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    return fig

def draw_share(fig,ax,cells,column,label,title,vmax=None):
    shown = cells[cells[column] > 0]
    if vmax is None:
        vmax = shown[column].quantile(0.99)
    lon_edges, lat_edges, grid = to_grid(shown, column)
    image = ax.pcolormesh(lon_edges, lat_edges, grid, cmap=SHARE_COLOURS, vmin=0, vmax=vmax)
    fig.colorbar(image, ax=ax, shrink=0.45, pad=0.02, label=label, orientation="horizontal")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    
def plot_period_maps(cells,title,countries,history_years):
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5))
    for ax in axes:
        setup_axes(ax, countries)

    draw_share(fig, axes[0], cells, "score_high_pct", "Days scored High (%)", "1. Weather risk: days the Fire Risk Score said High", vmax=100)
    draw_share(fig, axes[1], cells, "past_fire_days_per_year", "Fire days per year, same months", f"2. History: fires in {history_years[0]}-{history_years[-1]}")
    draw_share(fig, axes[2], cells, "fire_days", "Days with a hotspot","3. What happened this year")

    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=8, color=INK)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    return fig
    
def save_png(fig,name):
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_day_interactive(day,hotspots,date,level_column="score_level"):
    fig = go.Figure()
    for level in LEVELS:
        part = day[day[level_column] == level]
        hover = []
        for row in part.itertuples():
            hover.append(f"{row.grid_id} ({row.country})<br>{level} risk, score {row.risk_score}, "
                         f"model {row.probability:.0%}<br>max temp {row.temp_max_c:.1f} °C, "
                         f"rain 7 days {row.rainfall_7d_mm:.1f} mm<br>fire that day: {'yes' if row.fire else 'no'}")
        fig.add_trace(go.Scattermap(
            lat=part["latitude"], lon=part["longitude"], mode="markers", name=f"{level} risk",
            marker={"size": 6, "color": LEVEL_COLOURS[level], "opacity": 0.75},
            text=hover, hoverinfo="text",
        ))
    fig.add_trace(go.Scattermap(lat=hotspots["latitude"], lon=hotspots["longitude"], mode="markers", name="Hotspots that day",marker={"size": 3, "color": "black"}, hoverinfo="skip"))
    fig.update_layout(
        map={"style": "open-street-map", "center": {"lat": 17, "lon": 101}, "zoom": 4.3},
        title={"text": f"Fire risk on {pd.Timestamp(date).date()} (Fire Risk Score) and that day's hotspots<br>"
                       f"<sup>{DISCLAIMER}</sup>", "x": 0.01},
        height=800, margin={"l": 10, "r": 10, "t": 70, "b": 10},
        legend={"x": 0.01, "y": 0.02, "bgcolor": "rgba(255,255,255,0.85)"},
    )
    return fig