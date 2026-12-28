import pandas as pd 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier,export_text
import config 
from analysis import weather_links 
from features import fire_history

WEATHER_FEATURES=["temp_max_c","rainfall_7d_mm","dry_days","wind_speed_kmh","soil_moisture"]

LANDCOVER_FEATURES=["forest_pct","grassland_pct","cropland_pct"]

FEATURES=WEATHER_FEATURES+LANDCOVER_FEATURES 

CALENDAR_FEATURES=["month","is_dry_season"]

HISTORY_FEATURES=["past_fire_days"]

FINAL_FEATURES=FEATURES+HISTORY_FEATURES

LEAKAGE_COLUMNS=["hotspot_count","frp_max","frp_sum","near_fire","sample_weight"]

TRAIN_YEARS=[2020,2021,2022]
VALID_YEARS=[2023]
TEST_YEARS=[2024,2025]
FINAL_TRAIN_YEARS=[2021,2022]

def load_training_sample(columns=None,verbose=True):
    if columns is None:
        columns = ["grid_id", "date", "year", "country", "fire", "sample_weight"] + FEATURES + CALENDAR_FEATURES + ["land_cover_dominant"]
    table = pd.read_parquet(config.PROCESSED_FILES["training_sample"], columns=columns)
    if "grid_id" in table.columns and "year" in table.columns:
        table = fire_history.add_fire_history(table, verbose=False)
    if verbose:
        print(f"Training sample: {len(table):,} rows, {table['fire'].mean() * 100:.1f}% with fire")
    return table
    
def load_natural_sample(years=None,fraction=0.05,verbose=True):
    if years is None:
        years = TEST_YEARS
    columns = (["grid_id", "date", "year", "month", "country", "fire", "is_dry_season", "land_cover_dominant", "fire_weather_index"] + FEATURES)
    table = weather_links.sample_cell_days(years=years, fraction=fraction, columns=columns, verbose=verbose)
    return fire_history.add_fire_history(table, verbose=False)

def time_split(table,train_years=None,valid_years=None,test_years=None,verbose=True):
    if train_years is None:
        train_years = TRAIN_YEARS
    if valid_years is None:
        valid_years = VALID_YEARS
    if test_years is None:
        test_years = TEST_YEARS
    parts = {
        "train": table[table["year"].isin(train_years)],
        "valid": table[table["year"].isin(valid_years)],
        "test": table[table["year"].isin(test_years)],
    }
    if verbose:
        for name, part in parts.items():
            years = sorted(part["year"].unique())
            print(f"{name:5s} {years}: {len(part):,} rows, {part['fire'].mean() * 100:.1f}% with fire")
    return parts
    
def check_no_overlap(parts):
    rows = []
    for name, part in parts.items():
        rows.append({"part": name, "first_date": part["date"].min().date(), "last_date": part["date"].max().date(), "rows": len(part)})
    result = pd.DataFrame(rows)
    ordered = True
    for i in range(len(result) - 1):
        if result["last_date"].iloc[i] >= result["first_date"].iloc[i + 1]:
            ordered = False
    print("Parts follow each other in time with no overlap:", ordered)
    return result
    
def train_logistic(table,features=None,use_weights=False):
    if features is None:
        features = FEATURES
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if use_weights:
        model.fit(table[features], table["fire"], logisticregression__sample_weight=table["sample_weight"])
    else:
        model.fit(table[features], table["fire"])
    return model
    
def train_tree(table,max_depth,features=None,min_samples_leaf=500,use_weights=False):
    if features is None:
        features = FEATURES
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=config.RANDOM_SEED)
    if use_weights:
        model.fit(table[features], table["fire"], sample_weight=table["sample_weight"])
    else:
        model.fit(table[features], table["fire"])
    return model
    
def fire_probability(model,table,features=None):
    if features is None:
        features = FEATURES
    return pd.Series(model.predict_proba(table[features])[:, 1], index=table.index)
    
def ranking_quality(table,probability):
    return roc_auc_score(table["fire"], probability)
    
def tune_tree_depth(train,valid,depths,features=None):
    rows = []
    for depth in depths:
        model = train_tree(train, depth, features=features)
        rows.append({
            "max_depth": depth,
            "leaves": model.get_n_leaves(),
            "train_ranking_quality": round(ranking_quality(train, fire_probability(model, train, features)), 3),
            "valid_ranking_quality": round(ranking_quality(valid, fire_probability(model, valid, features)), 3),
        })
    return pd.DataFrame(rows)
    
def logistic_coefficients(model,features=None):
    if features is None:
        features = FEATURES
    coefficients = model.named_steps["logisticregression"].coef_[0]
    result = pd.DataFrame({"feature": features, "coefficient": coefficients.round(3)})
    result["direction"] = "lower risk"
    result.loc[result["coefficient"] > 0, "direction"] = "higher risk"
    result["size"] = result["coefficient"].abs()
    return result.sort_values("size", ascending=False).drop(columns="size").reset_index(drop=True)
    
def tree_importance(model,features=None):
    if features is None:
        features = FEATURES
    result = pd.DataFrame({"feature": features, "importance": model.feature_importances_.round(3)})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)
    
def tree_rules(model,features=None):
    if features is None:
        features = FEATURES
    return export_text(model, feature_names=features, decimals=2, show_weights=False)
    
def always_no_fire_accuracy(table):
    return round((table["fire"] == 0).mean() * 100, 1)
    
def ranking_table(table,columns):
    rows = []
    for column in columns:
        rows.append({"method": column, "ranking_quality": round(ranking_quality(table, table[column]), 3)})
    return pd.DataFrame(rows).sort_values("ranking_quality", ascending=False).reset_index(drop=True)
    
def random_split_check(table,max_depth=12,test_share=0.4,features=None):
    shuffled = table.sample(frac=1, random_state=config.RANDOM_SEED)
    cut = int(len(shuffled) * (1 - test_share))
    random_train = shuffled.iloc[:cut]
    random_test = shuffled.iloc[cut:]
    parts = time_split(table, verbose=False)
    random_model = train_tree(random_train, max_depth, features=features)
    time_model = train_tree(parts["train"], max_depth, features=features)
    rows = [
        {"split": "random rows", "test_rows": len(random_test),
         "ranking_quality": round(ranking_quality(random_test, fire_probability(random_model, random_test, features)), 3)},
        {"split": "by time (test 2024-2025)", "test_rows": len(parts["test"]),
         "ranking_quality": round(ranking_quality(parts["test"], fire_probability(time_model, parts["test"], features)), 3)},
    ]
    return pd.DataFrame(rows)
    
def compare_models(table,probability_columns):
    rows = []
    for column in probability_columns:
        rows.append({
            "method": column,
            "ranking_quality": round(ranking_quality(table, table[column]), 3),
            "mean_predicted_pct": round(table[column].mean() * 100, 2),
            "actual_fire_rate_pct": round(table["fire"].mean() * 100, 2),
        })
    return pd.DataFrame(rows)
    
def probability_by_bins(table,probability_column,n_bins=10):
    groups = pd.qcut(table[probability_column], q=n_bins, duplicates="drop")
    result = table.groupby(groups, observed=True).agg(
        rows=("fire", "count"),
        mean_predicted=(probability_column, "mean"),
        actual_fire_rate=("fire", "mean"),
    )
    result["mean_predicted_pct"] = (result["mean_predicted"] * 100).round(2)
    result["actual_fire_rate_pct"] = (result["actual_fire_rate"] * 100).round(2)
    return result.drop(columns=["mean_predicted", "actual_fire_rate"]).reset_index(drop=True)