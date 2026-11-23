import pandas as pd 

OUTCOMES=["hit","false alarm","missed fire","quiet days"]

def confusion_counts(actual,alert):
    return {
        "hit": int(((actual == 1) & alert).sum()),
        "false alarm": int(((actual == 0) & alert).sum()),
        "missed fire": int(((actual == 1) & ~alert).sum()),
        "quiet day": int(((actual == 0) & ~alert).sum()),
    }
    
def confusion_table(actual,alert):
    counts = confusion_counts(actual, alert)
    return pd.DataFrame(
        [[counts["hit"], counts["missed fire"]], [counts["false alarm"], counts["quiet day"]]],
        index=["fire happened", "no fire"],
        columns=["alert", "no alert"],
    )
    
def alert_metrics(actual,alert):
    counts = confusion_counts(actual, alert)
    alerts = counts["hit"] + counts["false alarm"]
    fires = counts["hit"] + counts["missed fire"]
    precision = 0.0
    if alerts > 0:
        precision = counts["hit"] / alerts
    recall = 0.0
    if fires > 0:
        recall = counts["hit"] / fires
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    false_alarms_per_hit = None
    if counts["hit"] > 0:
        false_alarms_per_hit = round(counts["false alarm"] / counts["hit"], 1)
    return {
        "alert_share_pct": round(alerts / len(actual) * 100, 1),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_alarms_per_hit": false_alarms_per_hit,
    }
    
def threshold_table(table,probability_column,thresholds):
    rows = []
    for threshold in thresholds:
        row = {"threshold": threshold}
        row.update(alert_metrics(table["fire"], table[probability_column] >= threshold))
        rows.append(row)
    return pd.DataFrame(rows)
    
def best_f1_threshold(table,probability_column,thresholds):
    result = threshold_table(table, probability_column, thresholds)
    return float(result.loc[result["f1"].idxmax(), "threshold"])
    
def threshold_for_recall(table,probability_column,target_recall):
    fire_probabilities = table.loc[table["fire"] == 1, probability_column].sort_values(ascending=False)
    position = int(len(fire_probabilities) * target_recall) - 1
    return float(fire_probabilities.iloc[position])
    
def threshold_for_alert_share(table,probability_column,share):
    return float(table[probability_column].quantile(1 - share))
    
def compare_methods(table,alerts):
    rows = []
    for name, alert in alerts.items():
        row = {"method": name}
        row.update(alert_metrics(table["fire"], alert))
        rows.append(row)
    return pd.DataFrame(rows)
    
def label_outcomes(table,alert):
    outcome = pd.Series("quiet day", index=table.index)
    outcome[(table["fire"] == 1) & alert] = "hit"
    outcome[(table["fire"] == 0) & alert] = "false alarm"
    outcome[(table["fire"] == 1) & ~alert] = "missed fire"
    return pd.Categorical(outcome, categories=OUTCOMES, ordered=True)
    
def describe_outcomes(table,columns,outcome_column="outcome"):
    result = table.groupby(outcome_column, observed=True)[columns].median().round(2)
    result.insert(0, "cell_days", table.groupby(outcome_column, observed=True).size())
    return result
    
def outcomes_by_group(table,group,outcome_column="outcome"):
    counts = pd.crosstab(table[group], table[outcome_column])
    for outcome in OUTCOMES:
        if outcome not in counts.columns:
            counts[outcome] = 0
    counts = counts[OUTCOMES]
    fires = counts["hit"] + counts["missed fire"]
    alerts = counts["hit"] + counts["false alarm"]
    counts["recall_pct"] = (counts["hit"] / fires * 100).round(1)
    counts["precision_pct"] = (counts["hit"] / alerts * 100).round(1)
    return counts
    
def agreement_table(first_alert,second_alert,first_name,second_name):
    first = pd.Series(first_alert).map({True: f"{first_name}: alert", False: f"{first_name}: no alert"})
    second = pd.Series(second_alert).map({True: f"{second_name}: alert", False: f"{second_name}: no alert"})
    return pd.crosstab(first.values, second.values, rownames=[""], colnames=[""])