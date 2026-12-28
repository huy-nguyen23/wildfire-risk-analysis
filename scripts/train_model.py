import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import pipeline
from analysis import regional as rg,risk_score as rs 
from models import baseline as bl,model_file as mf 
from visualization import dashboard as db,risk_map as rm

log=logging.getLogger("train_model")

MODEL_PATH=config.DATA_DIR/"app"/"fire_model.json"

def example_days(natural):
    dry = natural["month"].isin([2, 3, 4])
    wet = natural["month"].isin([7, 8, 9])
    situations = [
        ("Dry season, a day with fire", dry & (natural["fire"] == 1)),
        ("Dry season, a day without fire", dry & (natural["fire"] == 0)),
        ("Rainy season (Jul-Sep)", wet),
    ]
    examples = {}
    for name, keep in situations:
        part = natural[keep]
        values = {}
        for feature in bl.FINAL_FEATURES:
            values[feature] = round(float(part[feature].median()), 2)
        examples[name] = values
    return examples

def usual_ranges(table):
    ranges = {}
    for feature in bl.FINAL_FEATURES:
        ranges[feature] = [round(float(table[feature].quantile(0.01)), 2), round(float(table[feature].quantile(0.99)), 2)]
    return ranges

def check_same_as_sklearn(model,content,natural,n=2000):
    rows = natural.sample(n=n, random_state=config.RANDOM_SEED)
    sklearn_chance = rm.final_probability(model, rows)
    biggest = 0.0
    for index, row in rows[bl.FINAL_FEATURES].iterrows():
        values = row.to_dict()
        biggest = max(biggest, abs(mf.fire_probability(content, values) - sklearn_chance[index]))
    return biggest

def train_and_save():
    for name in ["training_sample", "analysis_dataset"]:
        if not config.PROCESSED_FILES[name].exists():
            raise FileNotFoundError(f"{config.PROCESSED_FILES[name]} is missing. "
                                    "Run scripts/build_dataset.py first (see docs/SETUP.md).")
    model, medium_from, high_from = rm.train_final_model(verbose=False)
    log.info("    trained on %s; Medium from %s, High from %s (chosen on %s)", bl.FINAL_TRAIN_YEARS, medium_from, high_from, bl.VALID_YEARS)

    natural = bl.load_natural_sample(verbose=False)
    natural["probability"] = rm.final_probability(model, natural)
    natural = rs.add_risk_score(natural)
    results = db.alert_results(natural, "probability", high_from)
    by_country = rg.metrics_by_group(natural, "probability", high_from)

    content = mf.model_to_dict(model, bl.FINAL_FEATURES)
    content["levels"] = {"medium_from": medium_from, "high_from": high_from}
    content["trained_on"] = bl.FINAL_TRAIN_YEARS
    content["thresholds_chosen_on"] = bl.VALID_YEARS
    content["tested_on"] = bl.TEST_YEARS
    model_row = results.iloc[0]
    content["test_results"] = {
        "recall": float(model_row["recall"]), "precision": float(model_row["precision"]),
        "f1": float(model_row["f1"]), "alert_share_pct": float(model_row["alert_share_pct"]),
        "mean_predicted_pct": round(float(natural["probability"].mean() * 100), 2),
        "actual_fire_rate_pct": round(float(natural["fire"].mean() * 100), 2),
    }
    content["recall_by_country"] = {}
    for row in by_country.itertuples():
        content["recall_by_country"][row.country] = float(row.recall)
    content["examples"] = example_days(natural)
    content["ranges"] = usual_ranges(bl.load_natural_sample(years=bl.FINAL_TRAIN_YEARS, verbose=False))

    difference = check_same_as_sklearn(model, content, natural)
    log.info("    JSON formula vs scikit-learn: biggest difference %.2e", difference)
    if difference > 1e-4:
        raise ValueError(f"The saved model gives different chances from scikit-learn ({difference:.2e})")

    path = mf.save_model_file(content, MODEL_PATH)
    log.info("    test %s: recall %.2f, precision %.2f, F1 %.2f", bl.TEST_YEARS, model_row["recall"], model_row["precision"], model_row["f1"])
    log.info("    saved %s (%.1f KB)", config.short_path(path), path.stat().st_size / 1024)
    
def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the fire model and save it as data/app/fire_model.json for the app.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    pipeline.setup_logging(level=args.log_level, name="train_model")

    start = time.time()
    try:
        train_and_save()
    except (FileNotFoundError, ValueError) as error:
        log.error("FAILED - %s", error)
        return 1
    log.info("done in %.1f s", time.time() - start)
    return 0

if __name__ == "__main__":
    sys.exit(main())