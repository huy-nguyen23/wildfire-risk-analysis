import argparse 
import time 
import logging
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import pipeline

from analysis import descriptive as ds
from analysis import regional as rg 
from analysis import risk_score as rs 
from models import baseline as bl,evaluation as ev
from visualization import interactive as iv

log=logging.getLogger("make_charts") 

GROUPS = ["hotspots", "weather", "model", "map", "risk"]

DEFAULT_SELECTED = ["THA", "VNM"]

WEATHER = ["temp_max_c", "rainfall_7d_mm", "dry_days", "soil_moisture", "wind_speed_kmh"]

SAVE_HTML = False

def save(fig,name,png=True):
    if png:
        path = iv.save_png(fig, name)
        log.info("    saved %s", path.name)
    if SAVE_HTML:
        path = iv.save_html(fig, name)
        log.info("    saved %s", path.name)

def make_hotspot_charts(countries):
    cells = rg.build_country_cells(verbose=False)
    totals = ds.monthly_fire_totals(verbose=False)
    monthly = iv.monthly_by_country(totals, cells)
    seasonal = iv.seasonal_by_country(monthly)

    fig = iv.plot_monthly(monthly, "hotspots", title="Hotspots per month: Myanmar dominates because it is the largest country")
    save(fig, "hotspots_total_by_month")

    fig = iv.plot_monthly(monthly, "hotspots_per_1000km2", title="Hotspots per 1,000 km² per month: Cambodia and Laos burn the most for their size")
    save(fig, "hotspots_by_month")

    fig = iv.plot_seasonal(seasonal, "hotspots_per_1000km2", title="Fire season peaks in February (Cambodia), March (Myanmar, Thailand, Vietnam) and April (Laos)")
    save(fig, "fire_season_average_year")

    if countries is None:
        countries = DEFAULT_SELECTED
    names = []
    for country in countries:
        names.append(iv.COUNTRY_NAMES[country])
    fig = iv.plot_seasonal(seasonal, "hotspots_per_1000km2", countries=countries, title=f"Average year, selected countries: {', '.join(names)}")
    save(fig, "fire_season_selected")

    if SAVE_HTML:
        fig = iv.plot_country_dropdown(monthly, "hotspots_per_1000km2")
        save(fig, "hotspots_country_menu", png=False)

def make_weather_charts():
    scored = rs.add_risk_score(rs.sample_for_scoring(verbose=False))
    scored["risk_level"] = rs.risk_level(scored["risk_score"])

    summary = iv.level_summary(scored)
    for row in summary.to_dict("records"):
        log.info("    %-6s %s%% of fires, fire rate %s%%", row["risk_level"], row["share_of_fires_pct"], row["fire_rate_pct"])

    fig = iv.plot_weather_by_level(iv.weather_quantiles(scored, WEATHER), WEATHER, title="Higher risk levels are hotter and drier; inside a level, fire days are still a little drier")
    save(fig, "weather_by_risk_level")

    vietnam = scored[scored["country"] == "VNM"]
    fig = iv.plot_weather_by_level(iv.weather_quantiles(vietnam, WEATHER), WEATHER, title="Vietnam only: a third of fire days are scored Low, so the score misses them")
    save(fig, "weather_by_risk_level_vietnam")

def make_model_charts():
    sample = bl.load_training_sample(verbose=False)
    parts = bl.time_split(sample, verbose=False)
    logistic_weighted = bl.train_logistic(parts["train"], use_weights=True)

    valid_natural = bl.load_natural_sample(years=bl.VALID_YEARS, verbose=False)
    natural = bl.load_natural_sample(verbose=False)
    valid_natural["logistic_weighted"] = bl.fire_probability(logistic_weighted, valid_natural)
    natural["logistic_weighted"] = bl.fire_probability(logistic_weighted, natural)
    natural = rs.add_risk_score(natural)

    thresholds = [round(step / 100, 2) for step in range(1, 61)]
    best_f1 = ev.best_f1_threshold(valid_natural, "logistic_weighted", thresholds)
    log.info("    threshold with the best F1 on 2023: %s", best_f1)

    fig = iv.plot_score_vs_model(iv.score_vs_model_table(natural, "logistic_weighted"), title="Each score point raises the real fire rate; the model predicts about twice the real rate")
    save(fig, "score_vs_model_by_points")

    curve, score = iv.precision_recall_points(natural, "logistic_weighted", thresholds)
    fig = iv.plot_precision_recall(curve, score, title="Random cell-days 2024-2025: the score sits just below the model")
    save(fig, "score_vs_model_precision_recall")

    alerts = iv.monthly_alerts(natural, natural["logistic_weighted"] >= best_f1, natural["risk_score"] >= 5)
    fig = iv.plot_monthly_alerts(alerts, title="Score and model raise alerts in the same months as the fires")
    save(fig, "alerts_by_month")

def run_group(group,args):
    if group == "hotspots":
        make_hotspot_charts(args.countries)
    elif group == "weather":
        make_weather_charts()
    elif group == "model":
        make_model_charts()
    else:
        raise ValueError(f"Unknown group {group!r}. Known groups: {GROUPS}")

def build_parser():
    parser = argparse.ArgumentParser(description="Make the charts and maps (PNG files in figures/, HTML too with --html).")
    parser.add_argument("--only", choices=GROUPS, default=None, help="make only one group of charts")
    parser.add_argument("--countries", nargs="+", default=None, choices=list(iv.COUNTRY_NAMES.keys()), help="countries for the 'selected countries' chart and the map, e.g. --countries KHM LAO")
    parser.add_argument("--html", action="store_true", help="also save interactive HTML versions (to look at on this computer, not committed)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser
    
def main(argv=None):
    global SAVE_HTML
    args = build_parser().parse_args(argv)
    SAVE_HTML = args.html
    log_file = pipeline.setup_logging(level=args.log_level, name="charts")

    log.info("making charts - log file: %s", log_file)
    total_start = time.time()

    for number, group in enumerate(GROUPS, start=1):
        if args.only is not None and group != args.only:
            continue
        log.info("[%d/%d] %s: running", number, len(GROUPS), group)
        start = time.time()
        try:
            run_group(group, args)
        except (FileNotFoundError, ValueError) as error:
            log.error("[%d/%d] %s: FAILED - %s", number, len(GROUPS), group, error)
            return 1
        log.info("[%d/%d] %s: done in %.1f s", number, len(GROUPS), group, time.time() - start)

    log.info("all charts done in %.1f s", time.time() - total_start)
    return 0

if __name__ == "__main__":
    sys.exit(main())