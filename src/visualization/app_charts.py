import numpy as np
import pandas as pd 
import plotly.graph_objects as go
from analysis import descriptive
from visualization import interactive 

MAP_CENTER = {"lat": 16.5, "lon": 101.0}

HOTSPOT_SCALE = [[0, "#fde7c8"], [0.35, "#f6b26b"], [0.6, "#eb6834"], [0.8, "#b8302f"], [1, "#5c1414"]]

def filter_cell_month(cell_month,cells,countries,year=None,month=None):
    keep = cell_month["grid_id"].isin(cells.loc[cells["country"].isin(countries), "grid_id"])
    if year is not None:
        keep = keep & (cell_month["year"] == year)
    if month is not None:
        keep = keep & (cell_month["month"] == month)
    return cell_month[keep]
    
def per_cell(selection,cells):
    table = selection.groupby("grid_id").agg(hotspots=("hotspots", "sum"), fire_days=("fire_days", "sum"), high_days=("high_days", "sum"), days=("days", "sum"), mean_score=("mean_score", "mean")).reset_index()
    table["high_share_pct"] = (table["high_days"] / table["days"] * 100).round(1)
    table["mean_score"] = table["mean_score"].round(2)
    return table.merge(cells, on="grid_id", how="left")
    
def country_summary(cell_table):
    table = cell_table.groupby("country").agg(
        hotspots=("hotspots", "sum"), fire_days=("fire_days", "sum"),
        cells=("grid_id", "count"), area_km2=("area_km2", "sum"),
        high_share_pct=("high_share_pct", "mean"),
    ).reset_index()
    table["hotspots_per_1000km2"] = (table["hotspots"] / table["area_km2"] * 1000).round(1)
    table["fire_days_per_cell"] = (table["fire_days"] / table["cells"]).round(2)
    table["high_share_pct"] = table["high_share_pct"].round(1)
    table.insert(1, "name", table["country"].map(interactive.COUNTRY_NAMES))
    return table.sort_values("hotspots_per_1000km2", ascending=False).reset_index(drop=True)
    
def plot_cell_map(cell_table,column,label,colour_scale=None,log_colour=False,height=620):
    if colour_scale is None:
        colour_scale = HOTSPOT_SCALE
    shown = cell_table[cell_table[column] > 0]
    colour = shown[column]
    if log_colour:
        # a few cells have thousands of hotspots: a log scale keeps the others visible
        colour = np.log10(shown[column])

    hover = []
    for row in shown.itertuples():
        hover.append(f"{row.grid_id} ({interactive.COUNTRY_NAMES.get(row.country, row.country)}, {row.land_cover_dominant})" f"<br>{label}: {getattr(row, column):,}")

    fig = go.Figure(go.Scattermap(
        lat=shown["latitude"], lon=shown["longitude"], mode="markers", text=hover, hoverinfo="text",
        marker={"size": 5, "color": colour, "colorscale": colour_scale, "opacity": 0.85, "colorbar": {"title": label + (" (log10)" if log_colour else ""), "thickness": 12}},
    ))
    fig.update_layout(map={"style": "open-street-map", "center": MAP_CENTER, "zoom": 4.2},height=height, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    return fig
    
def highlight_year(fig,year):
    if year is not None:
        fig.add_vrect(x0=f"{year}-01-01", x1=f"{year}-12-31", fillcolor="#eda100", opacity=0.12, line_width=0)
    return fig
    
def monthly_risk_vs_fire(selection):
    table = selection.groupby("month").agg(high_days=("high_days", "sum"), fire_days=("fire_days", "sum"), days=("days", "sum")).reset_index()
    table["high_share_pct"] = (table["high_days"] / table["days"] * 100).round(1)
    table["fire_rate_pct"] = (table["fire_days"] / table["days"] * 100).round(2)
    return table
    
def plot_risk_vs_fire(table,title):
    months = []
    for month in table["month"]:
        months.append(descriptive.MONTH_NAMES[month - 1])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=months, y=table["high_share_pct"], name="Cell-days scored High (%)", marker_color="#eda100", yaxis="y"))
    fig.add_trace(go.Scatter(x=months, y=table["fire_rate_pct"], name="Cell-days with fire (%)", mode="lines+markers",line={"color": "#b8302f", "width": 2}, yaxis="y2"))
    fig.update_layout(yaxis={"title": "Scored High (%)"}, yaxis2={"title": "With fire (%)", "overlaying": "y", "side": "right", "showgrid": False})
    return interactive.finish_figure(fig, title, height=400)
    
def level_check(cell_table):
    table = cell_table.copy()
    level = pd.Series("Low", index=table.index)
    level[table["mean_score"] >= 3] = "Medium"
    level[table["mean_score"] >= 5] = "High"
    table["level"] = pd.Categorical(level, categories=["Low", "Medium", "High"], ordered=True)
    result = table.groupby("level", observed=False).agg(cells=("grid_id", "count"), fire_days=("fire_days", "sum"))
    result["share_of_cells_pct"] = (result["cells"] / result["cells"].sum() * 100).round(1)
    result["share_of_fire_days_pct"] = (result["fire_days"] / max(result["fire_days"].sum(), 1) * 100).round(1)
    return result.reset_index()

FEATURE_LABELS = {
    "temp_max_c": "Max temperature",
    "rainfall_7d_mm": "Rain in the last 7 days",
    "dry_days": "Dry days in a row",
    "wind_speed_kmh": "Wind speed",
    "soil_moisture": "Soil moisture",
    "forest_pct": "Forest share",
    "grassland_pct": "Grassland share",
    "cropland_pct": "Cropland share",
    "past_fire_days": "Fire days last year",
}

def plot_contributions(rows):
    ordered = sorted(rows, key=lambda row: abs(row["contribution"]))
    labels = []
    values = []
    colours = []
    hover = []
    for row in ordered:
        labels.append(FEATURE_LABELS[row["feature"]])
        values.append(round(row["contribution"], 2))
        colours.append("#b8302f" if row["contribution"] > 0 else "#2a78d6")
        hover.append(f"{FEATURE_LABELS[row['feature']]}: {row['value']:.2f} (average day {row['average']:.2f})")
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colours, text=[f"{v:+.2f}" for v in values], textposition="outside", hovertext=hover, hoverinfo="text"))
    fig.add_vline(x=0, line_color="#52514e", line_width=1)
    fig.update_xaxes(range=[min(min(values), 0) - 0.4, max(max(values), 0) + 0.4])
    fig.update_xaxes(title="Push on the risk (log-odds): right = higher, left = lower")
    fig = interactive.finish_figure(fig, "What drives this prediction, compared with an average day", height=420)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig