import json 
import math
from pathlib import Path 

LEVELS=["Low","Medium","High"]

def model_to_dict(model,features):
    scaler = model.named_steps["standardscaler"]
    logistic = model.named_steps["logisticregression"]
    return {
        "features": list(features),
        "means": [round(float(v), 6) for v in scaler.mean_],
        "stds": [round(float(v), 6) for v in scaler.scale_],
        "weights": [round(float(v), 6) for v in logistic.coef_[0]],
        "intercept": round(float(logistic.intercept_[0]), 6),
    }

def save_model_file(content,path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")
    return path
    
def load_model_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
    
def contributions(model,values):
    rows = []
    for feature, mean, std, weight in zip(model["features"], model["means"], model["stds"], model["weights"]):
        standardised = (values[feature] - mean) / std
        rows.append({"feature": feature, "value": values[feature], "average": mean, "contribution": weight * standardised})
    return rows
    
def fire_probability(model,values):
    log_odds = model["intercept"]
    for row in contributions(model, values):
        log_odds = log_odds + row["contribution"]
    return 1 / (1 + math.exp(-log_odds))
    
def probability_level(probability,medium_from,high_from):
    if probability >= high_from:
        return "High"
    if probability >= medium_from:
        return "Medium"
    return "Low"