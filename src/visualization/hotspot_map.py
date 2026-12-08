import json
import math
import numpy as np
import pandas as pd 
import folium 
from folium import plugins 
import matplotlib.pyplot as plt 
from matplotlib.colors import LinearSegmentedColormap 
import config 

FIRE_COLOURS = LinearSegmentedColormap.from_list("fire", ["#fde7c8", "#f6b26b", "#eb6834", "#b8302f", "#5c1414"])

INK = "#52514e"

COUNTRY_NAMES = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}

LANDCOVER_COLOURS = {"forest": "#1baf7a", "cropland": "#eda100", "grassland": "#e87ba4", "other": "#52514e", "unknown": "#9e9e9e"}

CONFIDENCE_LEVELS = ["low", "nominal", "high"]

POINT_COLUMNS = ["latitude", "longitude", "date", "year", "month", "frp", "confidence_level", "daynight", "type", "country"]

TILES = "OpenStreetMap"

def load_hotspots(years=None,verbose=True):
    if years is None:
        years = config.PROCESSING_YEARS
    points = pd.read_parquet(config.PROCESSED_FILES["firms_clean"], columns=POINT_COLUMNS,filters=[("year", "in", list(years))])

    n_before = len(points)
    points = points[points["type"].isin(config.FIRMS_FIRE_TYPES)].drop(columns="type")
    if verbose:
        print(f"Loaded {n_before:,} hotspots for {list(years)}; {n_before - len(points):,} non-vegetation points removed")
    return points.reset_index(drop=True)

def check_choices(values,allowed,what):
    for value in values:
        if value not in allowed:
            raise ValueError(f"Unknown {what} {value!r}. Choose from {allowed}")
    
def filter_hotspots(points,countries=None,months=None,confidence=None,verbose=True):
    steps = [("all", len(points))]
    result = points

    if countries is not None:
        check_choices(countries, list(COUNTRY_NAMES.keys()), "country")
        result = result[result["country"].isin(countries)]
        steps.append((f"countries {countries}", len(result)))
    if months is not None:
        check_choices(months, list(range(1, 13)), "month")
        result = result[result["month"].isin(months)]
        steps.append((f"months {months}", len(result)))
    if confidence is not None:
        check_choices(confidence, CONFIDENCE_LEVELS, "confidence level")
        result = result[result["confidence_level"].isin(confidence)]
        steps.append((f"confidence {confidence}", len(result)))

    if verbose:
        for name, n in steps:
            print(f"  {name:40s} {n:>10,} hotspots")
    return result.reset_index(drop=True)
    
def grid_ids_for(latitude,longitude,size=0.1):
    steps_per_degree = round(1 / size)
    lat_index = np.floor(latitude.to_numpy() * steps_per_degree + 0.5).astype("int64")
    lon_index = np.floor(longitude.to_numpy() * steps_per_degree + 0.5).astype("int64")
    ids = []
    for lat, lon in zip(lat_index, lon_index):
        ids.append(f"{lat / steps_per_degree:.1f}_{lon / steps_per_degree:.1f}")
    return ids

def add_landcover(points):
    landcover = pd.read_parquet(config.PROCESSED_FILES["landcover_cells"], columns=["grid_id", "land_cover_dominant"])
    result = points.copy()
    result["grid_id"] = grid_ids_for(result["latitude"], result["longitude"])
    result = result.merge(landcover, on="grid_id", how="left")
    result["land_cover_dominant"] = result["land_cover_dominant"].fillna("unknown")
    return result
    
def filter_landcover(points,land_cover=None,verbose=True):
    if land_cover is None:
        return points
    check_choices(land_cover, list(LANDCOVER_COLOURS.keys()), "land cover")
    result = points[points["land_cover_dominant"].isin(land_cover)].reset_index(drop=True)
    if verbose:
        print(f"  {'land cover ' + str(land_cover):40s} {len(result):>10,} hotspots")
    return result
    
def limit_points(points,max_points=30000,seed=config.RANDOM_SEED,verbose=True):
    if len(points) <= max_points:
        return points, 1.0
    share = max_points / len(points)
    sample = points.sample(n=max_points, random_state=seed).reset_index(drop=True)
    if verbose:
        print(f"  random sample for the map                {len(sample):>10,} hotspots ({share:.1%} of them)")
    return sample, share
    
def bounds_for(countries=None):
    if countries is None:
        countries = list(COUNTRY_NAMES.keys())
    west, south, east, north = 180, 90, -180, -90
    for country in countries:
        c_west, c_south, c_east, c_north = config.COUNTRY_BBOX_APPROX[country]
        west = min(west, c_west)
        south = min(south, c_south)
        east = max(east, c_east)
        north = max(north, c_north)
    return [[south, west], [north, east]]

def point_rows(points):
    rows = []
    for row in points.itertuples():
        rows.append([
            round(row.latitude, 4), round(row.longitude, 4), str(row.date.date()), round(row.frp, 1),
            row.confidence_level, row.land_cover_dominant, LANDCOVER_COLOURS[row.land_cover_dominant],
        ])
    return rows
    
MARKER_CALLBACK = """
function (row) {
    var marker = L.circleMarker(new L.LatLng(row[0], row[1]),
        {radius: 4, color: row[6], fillColor: row[6], fillOpacity: 0.8, weight: 1});
    marker.bindPopup("<b>" + row[2] + "</b><br>FRP: " + row[3] + " MW<br>Confidence: " + row[4]
                     + "<br>Land cover: " + row[5]);
    return marker;
}
"""

def add_title(fmap,title,subtitle):
    html = f"""
    <div style="position: fixed; top: 10px; left: 60px; z-index: 1000; background: white; padding: 8px 12px;
                border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-family: sans-serif; color: #52514e;">
        <div style="font-size: 15px; font-weight: bold;">{title}</div>
        <div style="font-size: 12px;">{subtitle}</div>
    </div>"""
    fmap.get_root().html.add_child(folium.Element(html))
    
def add_legend(fmap):
    items = ""
    for name, colour in LANDCOVER_COLOURS.items():
        items += f'<div><span style="display:inline-block; width:10px; height:10px; border-radius:5px; background:{colour}; margin-right:6px;"></span>{name}</div>'
    html = f"""
    <div style="position: fixed; bottom: 60px; left: 10px; z-index: 1000; background: white; padding: 8px 12px;
                border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-family: sans-serif; font-size: 12px; color: #52514e;">
        <div style="font-weight: bold; margin-bottom: 4px;">Land cover of the cell</div>{items}
    </div>"""
    fmap.get_root().html.add_child(folium.Element(html))
    
def add_zoom_buttons(fmap,countries):
    map_name = fmap.get_name()
    buttons = []
    region = json.dumps(bounds_for(countries))
    buttons.append(f'<button onclick=\'{map_name}.fitBounds({region})\'>Whole region</button>')
    for country in countries:
        box = json.dumps(bounds_for([country]))
        buttons.append(f'<button onclick=\'{map_name}.fitBounds({box})\'>{COUNTRY_NAMES[country]}</button>')
    html = f"""
    <div style="position: fixed; bottom: 30px; right: 10px; z-index: 1000; background: white; padding: 8px;
                border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.3); font-family: sans-serif; font-size: 12px;
                display: flex; flex-direction: column; gap: 4px;">
        <div style="font-weight: bold;">Zoom to</div>{''.join(buttons)}
    </div>"""
    fmap.get_root().html.add_child(folium.Element(html))
    
def make_hotspot_map(points,title,subtitle,countries=None,zoom_to=None):
    if countries is None:
        countries = sorted(points["country"].unique().tolist())
    if zoom_to is None:
        zoom_to = countries

    fmap = folium.Map(tiles=TILES, control_scale=True)
    fmap.fit_bounds(bounds_for(zoom_to))

    for country in countries:
        part = points[points["country"] == country]
        if len(part) == 0:
            continue
        layer = folium.FeatureGroup(name=f"{COUNTRY_NAMES[country]} ({len(part):,} points)")
        plugins.FastMarkerCluster(data=point_rows(part), callback=MARKER_CALLBACK).add_to(layer)
        layer.add_to(fmap)

    heat = folium.FeatureGroup(name="Density (heat map)", show=False)
    plugins.HeatMap(points[["latitude", "longitude"]].values.tolist(), radius=8, blur=10, min_opacity=0.3).add_to(heat)
    heat.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    add_title(fmap, title, subtitle)
    add_legend(fmap)
    add_zoom_buttons(fmap, countries)
    return fmap
    
def describe_filters(years,countries,months,confidence,land_cover):
    parts = []
    parts.append("years " + (", ".join(str(y) for y in years) if years is not None else "2020–2025"))
    if countries is not None:
        parts.append(", ".join(COUNTRY_NAMES[c] for c in countries))
    if months is not None:
        parts.append("months " + ", ".join(str(m) for m in months))
    if confidence is not None:
        parts.append("confidence " + ", ".join(confidence))
    if land_cover is not None:
        parts.append(", ".join(land_cover))
    return " | ".join(parts)
    
def draw_borders(ax,countries):
    if not config.BOUNDARIES_PATH.exists():
        return False
    import geopandas as gpd
    borders = gpd.read_file(config.BOUNDARIES_PATH)
    code_column = "ADM0_A3" if "ADM0_A3" in borders.columns else "adm0_a3"
    borders.boundary.plot(ax=ax, color="#b5b3ad", linewidth=0.5)
    borders[borders[code_column].isin(countries)].boundary.plot(ax=ax, color=INK, linewidth=0.8)
    return True
    
def make_static_map(points,title,subtitle,countries=None,gridsize=160):
    if countries is None:
        countries = sorted(points["country"].unique().tolist())
    (south, west), (north, east) = bounds_for(countries)

    fig, ax = plt.subplots(figsize=(7.5, 9))
    image = ax.hexbin(points["longitude"], points["latitude"], gridsize=gridsize, bins="log", mincnt=1,cmap=FIRE_COLOURS, extent=(west, east, south, north), linewidths=0)
    draw_borders(ax, countries)

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1 / math.cos(math.radians((south + north) / 2)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(color="#e6e4df", linewidth=0.5)
    fig.colorbar(image, ax=ax, label="Hotspots in each hexagon (log scale)", shrink=0.6, pad=0.02)
    ax.set_title(subtitle, loc="left", fontsize=9, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    plt.tight_layout()
    return fig

def save_static_map(fig,name):
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
    
def save_map(fmap,name):
    path = config.FIGURES_DIR / f"{name}.html"
    fmap.save(str(path))
    return path