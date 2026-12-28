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
from visualization import interactive as iv,hotspot_map as hm,risk_map as rm,dashboard as db

log=logging.getLogger("make_charts") 

GROUPS = ["hotspots", "weather", "model", "map", "risk","dashboard"]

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
    low_share = (vietnam.loc[vietnam["fire"] == 1, "risk_level"] == "Low").mean()
    fig = iv.plot_weather_by_level(iv.weather_quantiles(vietnam, WEATHER), WEATHER, title=f"Vietnam only: {low_share:.0%} of fire days are scored Low, so the score misses them")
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

    ratio = natural["logistic_weighted"].mean() / natural["fire"].mean()
    fig = iv.plot_score_vs_model(iv.score_vs_model_table(natural, "logistic_weighted"), title=f"Each score point raises the real fire rate; the model predicts about {ratio:.1f} times the real rate")
    save(fig, "score_vs_model_by_points")

    curve, score = iv.precision_recall_points(natural, "logistic_weighted", thresholds)
    fig = iv.plot_precision_recall(curve, score, title="Random cell-days 2024-2025: the score sits just below the model")
    save(fig, "score_vs_model_precision_recall")

    alerts = iv.monthly_alerts(natural, natural["logistic_weighted"] >= best_f1, natural["risk_score"] >= 5)
    fig = iv.plot_monthly_alerts(alerts, title="Score and model raise alerts in the same months as the fires")
    save(fig, "alerts_by_month")

def make_hotspot_map(args):
    points = hm.load_hotspots(years=args.years, verbose=False)
    log.info("    filters (hotspots left after each one):")
    points = hm.filter_hotspots(points, countries=args.countries, months=args.months, confidence=args.confidence, verbose=False)
    log.info("      after country / month / confidence: %s", f"{len(points):,}")
    points = hm.add_landcover(points)
    points = hm.filter_landcover(points, land_cover=args.land_cover, verbose=False)
    log.info("      after land cover:                   %s", f"{len(points):,}")
    if len(points) == 0:
        raise ValueError("No hotspot matches these filters")

    subtitle = hm.describe_filters(args.years, args.countries, args.months, args.confidence, args.land_cover)
    fig = hm.make_static_map(points, "Where the fire hotspots are", f"{subtitle} | {len(points):,} hotspots", countries=args.countries)
    path = hm.save_static_map(fig, args.map_name)
    log.info("    saved %s", path.name)

    if not SAVE_HTML:
        return

    n_matching = len(points)
    points, share = hm.limit_points(points, max_points=args.max_points, verbose=False)
    log.info("      shown on the map:                   %s (%.1f%%)", f"{len(points):,}", share * 100)

    subtitle += f" | {n_matching:,} hotspots"
    if share < 1:
        subtitle += f", random {share:.1%} shown"
    fmap = hm.make_hotspot_map(points, "VIIRS fire hotspots", subtitle, countries=args.countries)

    path = hm.save_map(fmap, args.map_name)
    log.info("    saved %s (%.1f MB)", path.name, path.stat().st_size / (1024 * 1024))

def log_table(table):
    for line in table.to_string(index=False).splitlines():
        log.info("      %s", line)
        
def make_risk_maps(args):
    date = rm.pd.Timestamp(args.date)
    months = args.months if args.months is not None else [2, 3, 4]
    if date.month not in months:
        months = sorted(months + [date.month])
    countries = args.countries if args.countries is not None else list(hm.COUNTRY_NAMES.keys())

    model, medium_from, high_from = rm.train_final_model(verbose=False)
    log.info("    model levels: Medium from %s, High from %s", medium_from, high_from)
    panel = rm.load_period(date.year, months, verbose=False)
    panel = panel[panel["country"].isin(countries)].reset_index(drop=True)
    panel = rm.add_levels(panel, model, medium_from, high_from)

    # 1. One day: risk level of every cell, with that day's hotspots on top
    day = rm.one_day(panel, date)
    hotspots = rm.hotspots_on(date, countries)
    for column in ["score_level", "model_level"]:
        log.info("    %s on %s (does the map match the fires?):", column, date.date())
        log_table(rm.level_check(day, column))
    fig = rm.plot_day_maps(day, hotspots, date, countries, medium_from, high_from)
    path = rm.save_png(fig, "risk_map_day")
    log.info("    saved %s", path.name)
    if SAVE_HTML:
        path = iv.save_html(rm.plot_day_interactive(day, hotspots, date), "risk_map_day")
        log.info("    saved %s", path.name)

    # 2. Whole period: how often each cell was High, next to how often it really burned
    cells = rm.cell_summary(panel)
    rho = rm.spearman(cells, "score_high_pct", "fire_days")
    log.info("    Spearman, days scored High vs days with fire, per cell: %s", rho)
    log.info("    riskiest cells by the score vs the fires they had:")
    log_table(rm.top_cells_check(cells, "score_high_pct"))
    log.info("    riskiest cells by the model vs the fires they had:")
    log_table(rm.top_cells_check(cells, "mean_probability"))

    # 3. History: do the cells that burned in earlier years burn again?
    cells, history_years = rm.add_history(cells, date.year, months)
    log.info("    cells that burned most in %s vs the fires they had this year:", history_years)
    log_table(rm.top_cells_check(cells, "past_fire_days_per_year"))
    rho_history = rm.spearman(cells, "past_fire_days_per_year", "fire_days")
    log.info("    Spearman, past fire days vs fire days this year, per cell: %s", rho_history)

    month_names = ", ".join(ds.MONTH_NAMES[m - 1] for m in months)
    by_score = rm.top_cells_check(cells, "score_high_pct", shares=[20]).iloc[0]
    by_history = rm.top_cells_check(cells, "past_fire_days_per_year", shares=[20]).iloc[0]
    title = (f"{month_names} {date.year}, the riskiest 20% of cells: {by_score['share_of_fire_days_pct']:.0f}% of the "
             f"fire days by weather risk, {by_history['share_of_fire_days_pct']:.0f}% by fire history")
    fig = rm.plot_period_maps(cells, title, countries, history_years)
    path = rm.save_png(fig, "risk_map_period")
    log.info("    saved %s", path.name)

def make_dashboard_page():
    # 1. Where and when: hotspot totals per country and month
    cells = rg.build_country_cells(verbose=False)
    totals = ds.monthly_fire_totals(verbose=False)
    ranking = db.country_ranking(totals, cells)
    seasonal = iv.seasonal_by_country(iv.monthly_by_country(totals, cells))
    points = hm.load_hotspots(verbose=False)
    log.info("    ranking of the countries:")
    log_table(ranking)

    # 2. Can we predict it: model and score on random cell-days of the test years
    model, medium_from, high_from = rm.train_final_model(verbose=False)
    natural = bl.load_natural_sample(verbose=False)
    natural["probability"] = rm.final_probability(model, natural)
    natural = rs.add_risk_score(natural)
    alerts = db.alert_results(natural, "probability", high_from)
    by_country = rg.metrics_by_group(natural, "probability", high_from)
    log.info("    model and score on %s:", bl.TEST_YEARS)
    log_table(alerts)

    # 3. Fire history vs weather risk in the last dry season
    last_year = max(config.PROCESSING_YEARS)
    months = [2, 3, 4]
    panel = rm.add_levels(rm.load_period(last_year, months, verbose=False), model, medium_from, high_from)
    period_cells, history_years = rm.add_history(rm.cell_summary(panel), last_year, months)
    history_check = {
        "year": last_year,
        "weather_pct": rm.top_cells_check(period_cells, "score_high_pct", shares=[20]).iloc[0]["share_of_fire_days_pct"],
        "history_pct": rm.top_cells_check(period_cells, "past_fire_days_per_year", shares=[20]).iloc[0]["share_of_fire_days_pct"],
    }
    del panel

    test_years = f"{bl.TEST_YEARS[0]}-{bl.TEST_YEARS[-1]}"
    kpis = db.make_kpis(totals, ranking, alerts, test_years)
    insights = db.write_insights(ranking, alerts, by_country, history_check, db.dry_season_share(totals))
    log.info("    insights:")
    for number, sentence in enumerate(insights, start=1):
        log.info("      %d. %s", number, sentence)

    title = "Wildfire hotspots in mainland Southeast Asia, 2020-2025"
    fig = db.make_dashboard(kpis, ranking, seasonal, points, by_country, insights, title)
    path = db.save_png(fig)
    log.info("    saved %s", path.name)

    if SAVE_HTML:
        monthly = iv.monthly_by_country(totals, cells)
        curve, score = iv.precision_recall_points(natural, "probability", [round(step / 100, 2) for step in range(1, 61)])
        figures = [
            ("When: hotspots per 1,000 km² by month", iv.plot_monthly(monthly, "hotspots_per_1000km2", title="Click a country in the legend to hide it")),
            ("Can we predict it? Model vs Fire Risk Score", iv.plot_precision_recall(curve, score, title=f"Random cell-days {test_years}")),
        ]
        images = []
        for heading, file_name in [("Where: hotspot density", "hotspot_map.png"), ("Risk map vs fire history", "risk_map_period.png"), ("Same model, five countries", "model_by_country.png")]:
            if (config.FIGURES_DIR / file_name).exists():
                images.append((heading, file_name))
        page = db.dashboard_html(title, kpis, ranking, figures, images, insights)
        path = db.save_html(page)
        log.info("    saved %s", path.name)

def run_group(group,args):
    if group == "hotspots":
        make_hotspot_charts(args.countries)
    elif group == "weather":
        make_weather_charts()
    elif group == "model":
        make_model_charts()
    elif group == "map":
        make_hotspot_map(args)
    elif group == "risk":
        make_risk_maps(args)
    elif group == "dashboard":
        make_dashboard_page() 
    else:
        raise ValueError(f"Unknown group {group!r}. Known groups: {GROUPS}")

def build_parser():
    parser = argparse.ArgumentParser(description="Make the charts and maps (PNG files in figures/, HTML too with --html).")
    parser.add_argument("--only", choices=GROUPS, default=None, help="make only one group of charts")
    parser.add_argument("--countries", nargs="+", default=None, choices=list(iv.COUNTRY_NAMES.keys()), help="countries for the 'selected countries' chart and the map, e.g. --countries KHM LAO")
    
    parser.add_argument("--years", nargs="+", type=int, default=[2025], choices=config.PROCESSING_YEARS, help="map: years to show (default 2025)")
    parser.add_argument("--months", nargs="+", type=int, default=None, choices=list(range(1, 13)), help="map and risk: months to use, e.g. --months 2 3 4 (risk default: 2 3 4)")
    parser.add_argument("--confidence", nargs="+", default=None, choices=hm.CONFIDENCE_LEVELS, help="map: FIRMS confidence levels to keep")
    parser.add_argument("--land-cover", nargs="+", default=None, choices=list(hm.LANDCOVER_COLOURS.keys()), help="map: land cover of the cell")
    parser.add_argument("--max-points", type=int, default=30000, help="map: at most this many points (a random sample if there are more)")
    parser.add_argument("--map-name", default="hotspot_map", help="map: file name in figures/, without .png / .html")
    parser.add_argument("--date", default="2025-03-15", help="risk: the day for the daily risk map (its year and --months give the period map)")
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