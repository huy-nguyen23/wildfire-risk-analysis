import pandas as pd 
from sklearn.metrics import roc_auc_score
import config
from features import dataset_build
from analysis import descriptive 
from models import baseline,evaluation 

DRY_MONTHS=config.DRY_SEASON_MONTHS

PROFILE_COLUMNS = [
    "fire_days_per_cell", "dry_season_share_pct", "forest_pct", "cropland_pct",
    "dry_rainfall_7d_mm", "dry_soil_moisture", "dry_temp_max_c",
]

WET_RAIN_MM=20

def build_country_cells(verbose=True):
    cells = dataset_build.load_cell_countries()
    cells = cells[cells["in_study_area"] == 1].reset_index(drop=True)
    cells = cells[["grid_id", "latitude", "country"]]

    landcover = pd.read_parquet(config.PROCESSED_FILES["landcover_cells"])
    landcover = landcover[["grid_id", "land_cover_dominant", "forest_pct", "grassland_pct", "cropland_pct"]]
    cells = cells.merge(landcover, on="grid_id", how="left")

    areas = []
    for lat in cells["latitude"]:
        areas.append(descriptive.cell_area_km2(lat))
    cells["area_km2"] = areas

    if verbose:
        print(f"Grid cells in the study area: {len(cells):,} ({cells['area_km2'].sum():,.0f} km2)")
    return cells

def size_and_density(totals,cells):
    n_years = totals["year"].nunique()
    with_country = descriptive.add_cell_info(totals, cells, ["country"])

    sums = with_country.groupby("country").agg(hotspots=("hotspots", "sum"), fire_days=("fire_days", "sum"))
    size = cells.groupby("country").agg(cells=("grid_id", "count"), area_km2=("area_km2", "sum"))
    table = size.join(sums)

    table["hotspots_per_year"] = (table["hotspots"] / n_years).round(0)
    table["hotspots_per_1000km2"] = (table["hotspots"] / n_years / table["area_km2"] * 1000).round(1)
    table["fire_days_per_cell"] = (table["fire_days"] / n_years / table["cells"]).round(2)
    table["area_km2"] = table["area_km2"].round(0)
    return table[["cells", "area_km2", "hotspots_per_year", "hotspots_per_1000km2", "fire_days_per_cell"]]

def season_summary(totals,cells,dry_months=None):
    if dry_months is None:
        dry_months = DRY_MONTHS
    with_country = descriptive.add_cell_info(totals, cells, ["country"])
    by_month = with_country.groupby(["country", "month"])["fire_days"].sum().reset_index()

    rows = []
    for country, part in by_month.groupby("country"):
        total = part["fire_days"].sum()
        in_dry = part.loc[part["month"].isin(dry_months), "fire_days"].sum()
        peak = part.loc[part["fire_days"].idxmax(), "month"]
        rows.append({
            "country": country,
            "peak_month": descriptive.MONTH_NAMES[peak - 1],
            "dry_season_share_pct": round(in_dry / total * 100, 1),
        })
    return pd.DataFrame(rows).set_index("country")

def landcover_mix(cells):
    table = cells.groupby("country")[["forest_pct", "grassland_pct", "cropland_pct"]].mean()
    return table.round(1)

def dry_season_weather(sample,dry_months=None):
    if dry_months is None:
        dry_months = DRY_MONTHS
    dry = sample[sample["month"].isin(dry_months)]
    table = dry.groupby("country")[["rainfall_7d_mm", "soil_moisture", "temp_max_c"]].median()
    table = table.rename(columns={
        "rainfall_7d_mm": "dry_rainfall_7d_mm",
        "soil_moisture": "dry_soil_moisture",
        "temp_max_c": "dry_temp_max_c",
    })
    return table.round(2)

def country_profile(totals,cells,sample):
    profile = size_and_density(totals, cells)
    profile = profile.join(season_summary(totals, cells))
    profile = profile.join(landcover_mix(cells))
    profile = profile.join(dry_season_weather(sample))
    return profile.sort_values("fire_days_per_cell", ascending=False).reset_index()

def standardise(profile,columns=None):
    if columns is None:
        columns = PROFILE_COLUMNS
    table = profile.set_index("country")[columns]
    return ((table - table.mean()) / table.std()).round(2)

def country_distances(z_table):
    countries = list(z_table.index)
    result = pd.DataFrame(0.0, index=countries, columns=countries)
    for first in countries:
        for second in countries:
            difference = z_table.loc[first] - z_table.loc[second]
            result.loc[first, second] = round(float((difference ** 2).sum() ** 0.5), 2)
    return result

def closest_country(distances):
    rows = []
    for country in distances.index:
        others = distances.loc[country].drop(country)
        rows.append({"country": country, "closest": others.idxmin(), "distance": others.min(),
                     "furthest": others.idxmax(), "furthest_distance": others.max()})
    return pd.DataFrame(rows)

def metrics_by_group(table,probability_column,threshold,group="country"):
    rows = []
    for name, part in table.groupby(group, observed=True):
        alert = part[probability_column] >= threshold
        fire_rate = part["fire"].mean()
        row = {group: name, "cell_days": len(part), "fire_rate_pct": round(fire_rate * 100, 2)}
        row["ranking_quality"] = round(roc_auc_score(part["fire"], part[probability_column]), 3)
        row["mean_predicted_pct"] = round(part[probability_column].mean() * 100, 2)
        row.update(evaluation.alert_metrics(part["fire"], alert))
        row["lift"] = round(row["precision"] / fire_rate, 1)
        rows.append(row)
    return pd.DataFrame(rows)

def train_by_country(train,features=None,use_weights=True):
    models = {}
    for country, part in train.groupby("country"):
        models[country] = baseline.train_logistic(part, features=features, use_weights=use_weights)
    return models

def global_vs_own_model(table,global_column,country_models,features=None):
    rows = []
    for country, part in table.groupby("country"):
        own = baseline.fire_probability(country_models[country], part, features)
        rows.append({
            "country": country,
            "global_model": round(roc_auc_score(part["fire"], part[global_column]), 3),
            "own_country_model": round(roc_auc_score(part["fire"], own), 3),
        })
    result = pd.DataFrame(rows)
    result["gain"] = (result["own_country_model"] - result["global_model"]).round(3)
    return result
    
def add_own_model_probability(table,country_models,column='own_model',features=None):
    result = table.copy()
    result[column] = 0.0
    for country, part in result.groupby("country"):
        result.loc[part.index, column] = baseline.fire_probability(country_models[country], part, features)
    return result

def thresholds_by_country(valid,probability_column,target_recall):
    thresholds = {}
    for country, part in valid.groupby("country"):
        thresholds[country] = evaluation.threshold_for_recall(part, probability_column, target_recall)
    return thresholds

def alert_with_thresholds(table,probability_column,thresholds):
    limit = table["country"].map(thresholds)
    return table[probability_column] >= limit

def compare_threshold_rules(table,alerts,metric_columns=None):
    if metric_columns is None:
        metric_columns = ["recall", "precision", "alert_share_pct"]
    rows = []
    for rule, alert in alerts.items():
        for country, part in table.groupby("country"):
            row = {"rule": rule, "country": country}
            row.update(evaluation.alert_metrics(part["fire"], alert[part.index]))
            rows.append(row)
    result = pd.DataFrame(rows)
    return result.pivot(index="country", columns="rule", values=metric_columns)

def fire_conditions(table,columns,group='country'):
    medians = table.groupby([group, "fire"])[columns].median().round(2)
    return medians.unstack("fire")

def wet_fire_share(table,wet_rain_mm=WET_RAIN_MM,group="country"):
    fires = table[table["fire"] == 1]
    rows = []
    for name, part in fires.groupby(group):
        rows.append({
            group: name,
            "fire_days": len(part),
            "after_wet_week_pct": round((part["rainfall_7d_mm"] > wet_rain_mm).mean() * 100, 1),
            "outside_jan_apr_pct": round((~part["month"].isin(DRY_MONTHS)).mean() * 100, 1),
        })
    return pd.DataFrame(rows)

def recall_by_country_month(table,alert):
    result = table[["country", "month", "fire"]].copy()
    result["hit"] = (result["fire"] == 1) & alert
    fires = result[result["fire"] == 1]
    counts = fires.groupby(["country", "month"]).agg(fire_days=("fire", "sum"), hits=("hit", "sum"))
    counts["recall_pct"] = (counts["hits"] / counts["fire_days"] * 100).round(1)
    return counts.reset_index()

def recall_table(month_recall,min_fire_days=30):
    recall = month_recall.pivot(index="country", columns="month", values="recall_pct")
    fire_days = month_recall.pivot(index="country", columns="month", values="fire_days").fillna(0)
    return recall.where(fire_days >= min_fire_days)

def latitude_band(latitude,edges=None):
    if edges is None:
        edges = [0, 12, 16, 20, 30]
    labels = []
    for i in range(len(edges) - 1):
        labels.append(f"{edges[i]}-{edges[i + 1]}°N")
    return pd.cut(latitude, bins=edges, labels=labels) 