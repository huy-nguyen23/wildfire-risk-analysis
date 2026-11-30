import pandas as pd 
import plotly.graph_objects as go
from plotly.subplots import make_subplots 
import config 
from analysis import descriptive 
from models import evaluation 

COUNTRY_NAMES = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}

COUNTRY_COLOURS = {"KHM": "#2a78d6", "LAO": "#eb6834", "MMR": "#1baf7a", "THA": "#eda100", "VNM": "#e87ba4"}

LEVEL_COLOURS = {"Low": "#2a78d6", "Medium": "#eda100", "High": "#eb6834"}

FIRE_COLOURS = {0: "#2a78d6", 1: "#eb6834"}

INK = "#52514e"

TEMPLATE = "plotly_white"

WEATHER_LABELS = {
    "temp_max_c": "Max temperature (°C)",
    "rainfall_7d_mm": "Rainfall, last 7 days (mm)",
    "dry_days": "Consecutive dry days",
    "wind_speed_kmh": "Wind speed (km/h)",
    "soil_moisture": "Soil moisture (m³/m³)",
}

SHORT_LABELS = {
    "temp_max_c": "Max temp (°C)",
    "rainfall_7d_mm": "Rain 7 days (mm)",
    "dry_days": "Dry days",
    "wind_speed_kmh": "Wind (km/h)",
    "soil_moisture": "Soil moisture",
}

def pick_countries(countries=None):
    if countries is None:
        return list(COUNTRY_NAMES.keys())
    if isinstance(countries, str):
        countries = [countries]
    for country in countries:
        if country not in COUNTRY_NAMES:
            raise ValueError(f"Unknown country {country!r}. Choose from {list(COUNTRY_NAMES.keys())}")
    return list(countries)

def finish_figure(fig,title,height=450):
    fig.update_layout(
        template=TEMPLATE,
        title={"text": title, "x": 0.01, "xanchor": "left"},
        height=height,
        font={"color": INK},
        legend={"orientation": "h", "y": -0.18},
        hovermode="x unified",
        margin={"l": 60, "r": 30, "t": 70, "b": 60},
    )
    return fig

def save_html(fig,name):
    path = config.FIGURES_DIR / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path
    
def save_png(fig,name,width=1100,scale=2):
    still = go.Figure(fig)
    still.update_xaxes(rangeslider={"visible": False})
    still.update_layout(updatemenus=[])
    path = config.FIGURES_DIR / f"{name}.png"
    still.write_image(path, width=width, height=fig.layout.height, scale=scale)
    return path
    
def monthly_by_country(totals,cells):
    with_country = descriptive.add_cell_info(totals, cells, ["country"])
    table = with_country.groupby(["country", "year", "month"]).agg(hotspots=("hotspots", "sum"), fire_days=("fire_days", "sum")).reset_index()

    area = cells.groupby("country")["area_km2"].sum()
    n_cells = cells.groupby("country")["grid_id"].count()
    table["hotspots_per_1000km2"] = (table["hotspots"] / table["country"].map(area) * 1000).round(2)
    table["fire_days_per_cell"] = (table["fire_days"] / table["country"].map(n_cells)).round(3)
    table["date"] = pd.to_datetime(dict(year=table["year"], month=table["month"], day=1))
    return table.sort_values(["country", "date"]).reset_index(drop=True)

def seasonal_by_country(monthly):
    columns = ["hotspots", "fire_days", "hotspots_per_1000km2", "fire_days_per_cell"]
    table = monthly.groupby(["country", "month"])[columns].mean().round(2).reset_index()
    return table
    
def plot_monthly(monthly,column='hotspots_per_1000km2',countries=None,title=None):
    countries = pick_countries(countries)
    fig = go.Figure()
    for country in countries:
        part = monthly[monthly["country"] == country]
        fig.add_trace(go.Scatter(
            x=part["date"], y=part[column], mode="lines", name=COUNTRY_NAMES[country],line={"color": COUNTRY_COLOURS[country], "width": 2}, hovertemplate="%{y:,.1f}",
        ))
    fig.update_yaxes(title=column)
    fig.update_xaxes(rangeslider={"visible": True})
    if title is None:
        title = f"{column} by month, 2020-2025 (click a country in the legend to hide it)"
    return finish_figure(fig, title)
    
def plot_seasonal(seasonal,column="hotspots_per_1000km2",countries=None,title=None):
    countries = pick_countries(countries)
    fig = go.Figure()
    for country in countries:
        part = seasonal[seasonal["country"] == country]
        fig.add_trace(go.Scatter(
            x=[descriptive.MONTH_NAMES[m - 1] for m in part["month"]], y=part[column], mode="lines+markers", name=COUNTRY_NAMES[country],
            line={"color": COUNTRY_COLOURS[country], "width": 2},
            hovertemplate="%{y:,.1f}",
        ))
    fig.update_yaxes(title=f"{column}, average month")
    if title is None:
        title = f"Average year: {column} by month"
    return finish_figure(fig, title)
    
def plot_country_dropdown(monthly,column="hotspots_per_1000km2",title=None):
    countries = pick_countries(None)
    fig = go.Figure()
    for country in countries:
        part = monthly[monthly["country"] == country]
        fig.add_trace(go.Scatter(x=part["date"], y=part[column], mode="lines", name=COUNTRY_NAMES[country],line={"color": COUNTRY_COLOURS[country], "width": 2}))

    buttons = [{"label": "All countries", "method": "update", "args": [{"visible": [True] * len(countries)}]}]
    for country in countries:
        visible = []
        for other in countries:
            visible.append(other == country)
        buttons.append({"label": COUNTRY_NAMES[country], "method": "update", "args": [{"visible": visible}]})

    fig.update_layout(updatemenus=[{"buttons": buttons, "x": 1.0, "xanchor": "right", "y": 1.12, "yanchor": "top"}])
    fig.update_yaxes(title=column)
    if title is None:
        title = f"{column} by month - choose a country"
    return finish_figure(fig, title)
    
def weather_quantiles(table,columns,group="risk_level"):
    rows = []
    for (level, fire), part in table.groupby([group, "fire"], observed=True):
        for column in columns:
            values = part[column].dropna()
            rows.append({
                group: level, 
                "fire": fire, 
                "variable": column, 
                "cell_days": len(values), 
                "q10": values.quantile(0.10), 
                "q25": values.quantile(0.25), 
                "median": values.median(), 
                "q75": values.quantile(0.75), 
                "q90": values.quantile(0.90),
            })
    return pd.DataFrame(rows)
    
def plot_weather_by_level(quantiles,columns,group="risk_level",levels=None,title=None):
    if levels is None:
        levels = ["Low", "Medium", "High"]
    fig = make_subplots(rows=1, cols=len(columns), subplot_titles=[SHORT_LABELS[c] for c in columns])

    for number, column in enumerate(columns, start=1):
        for fire, name in [(0, "No fire"), (1, "Fire")]:
            part = quantiles[(quantiles["variable"] == column) & (quantiles["fire"] == fire)]
            part = part.set_index(group).reindex(levels)
            fig.add_trace(go.Box(x=levels, q1=part["q25"], median=part["median"], q3=part["q75"], lowerfence=part["q10"], upperfence=part["q90"], name=name, marker_color=FIRE_COLOURS[fire], legendgroup=name, showlegend=(number == 1), offsetgroup=name,), row=1, col=number)

    fig.update_layout(boxmode="group")
    if title is None:
        title = "Weather by Fire Risk Score level (box: middle half, whiskers: 10th-90th percentile)"
    fig = finish_figure(fig, title, height=420)
    fig.update_layout(hovermode="closest")
    return fig
    
def level_summary(table,group="risk_level"):
    result = table.groupby(group, observed=True)["fire"].agg(cell_days="count", fire_days="sum")
    result["fire_rate_pct"] = (result["fire_days"] / result["cell_days"] * 100).round(2)
    result["share_of_fires_pct"] = (result["fire_days"] / result["fire_days"].sum() * 100).round(1)
    return result.reset_index()
    
def score_vs_model_table(table,probability_column):
    result = table.groupby("risk_score").agg(cell_days=("fire", "count"), fire_rate=("fire", "mean"), model_mean=(probability_column, "mean")).reset_index()
    result["fire_rate_pct"] = (result["fire_rate"] * 100).round(2)
    result["model_mean_pct"] = (result["model_mean"] * 100).round(2)
    return result.drop(columns=["fire_rate", "model_mean"])
    
def plot_score_vs_model(score_table,title=None):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=score_table["risk_score"], y=score_table["fire_rate_pct"], name="Actual share with fire (%)", marker_color="#eb6834", customdata=score_table["cell_days"], hovertemplate="score %{x}: %{y:.1f}% had fire (%{customdata:,} cell-days)<extra></extra>",))
    fig.add_trace(go.Scatter(x=score_table["risk_score"], y=score_table["model_mean_pct"], name="Model's average predicted chance (%)",mode="lines+markers", line={"color": "#2a78d6", "width": 2}, hovertemplate="score %{x}: model says %{y:.1f}%<extra></extra>",))
    fig.update_xaxes(title="Fire Risk Score (points)", dtick=1)
    fig.update_yaxes(title="Percent")
    if title is None:
        title = "Both the score and the model rise together"
    return finish_figure(fig, title)

def precision_recall_points(table,probability_column,thresholds,score_column="risk_score"):
    curve = evaluation.threshold_table(table, probability_column, thresholds)
    alerts = {}
    for points in sorted(table[score_column].unique()):
        if points > 0:
            alerts[points] = table[score_column] >= points
    score = evaluation.compare_methods(table, alerts).rename(columns={"method": "score_from"})
    return curve, score
    
def plot_precision_recall(curve,score,title=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["recall"], y=curve["precision"], mode="lines", name="ML model, every threshold", line={"color": "#2a78d6", "width": 2}, customdata=curve[["threshold", "alert_share_pct"]], hovertemplate="threshold %{customdata[0]}<br>recall %{x:.2f}, precision %{y:.2f}" "<br>alerts on %{customdata[1]}% of days<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=score["recall"], y=score["precision"], mode="markers+text", name="Fire Risk Score, alert from N points", marker={"color": "#eb6834", "size": 11, "line": {"color": "white", "width": 1.5}}, text=[f"{p}+" for p in score["score_from"]], textposition="top right", customdata=score[["score_from", "alert_share_pct"]], hovertemplate="score %{customdata[0]}+<br>recall %{x:.2f}, precision %{y:.2f}" "<br>alerts on %{customdata[1]}% of days<extra></extra>",
    ))
    fig.update_xaxes(title="Recall: share of fires that got an alert", range=[0, 1])
    fig.update_yaxes(title="Precision: share of alerts with a fire")
    if title is None:
        title = "Score vs model: hover a point to see its threshold"
    fig = finish_figure(fig, title, height=500)
    fig.update_layout(hovermode="closest")
    return fig
    
def monthly_alerts(table,model_alert,score_alert):
    result = table[["country", "month", "fire"]].copy()
    result["model_alert"] = model_alert.astype("int64")
    result["score_alert"] = score_alert.astype("int64")
    result = result.groupby(["country", "month"]).mean() * 100
    result = result.round(2).reset_index()
    return result.rename(columns={"fire": "fire_rate_pct", "model_alert": "model_alert_pct", "score_alert": "score_alert_pct"})
    
def plot_monthly_alerts(alerts,countries=None,title=None):
    countries = pick_countries(countries)
    fig = make_subplots(rows=1, cols=len(countries), shared_yaxes=True, subplot_titles=[COUNTRY_NAMES[c] for c in countries])
    for number, country in enumerate(countries, start=1):
        part = alerts[alerts["country"] == country]
        months = [descriptive.MONTH_NAMES[m - 1] for m in part["month"]]
        for column, name, colour, dash in [("score_alert_pct", "Score: High", "#eda100", "solid"), ("model_alert_pct", "Model: alert", "#2a78d6", "solid"), ("fire_rate_pct", "Days with fire", "#eb6834", "dot")]:
            fig.add_trace(go.Scatter(x=months, y=part[column], mode="lines", name=name, legendgroup=name, showlegend=(number == 1), line={"color": colour, "width": 2, "dash": dash}, hovertemplate=f"{name}: " + "%{y:.1f}%<extra></extra>"), row=1, col=number)
    fig.update_yaxes(title="Percent of cell-days", row=1, col=1)
    if title is None:
        title = "Share of days with an alert vs share of days with fire, by month"
    return finish_figure(fig, title, height=420)