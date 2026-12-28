import html 
import pandas as pd 
import matplotlib.pyplot as plt
import config 
from analysis import descriptive,regional
from models import evaluation
from visualization import hotspot_map

COUNTRY_NAMES = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}

COUNTRY_COLOURS = {"KHM": "#2a78d6", "LAO": "#eb6834", "MMR": "#1baf7a", "THA": "#eda100", "VNM": "#e87ba4"}

INK = "#52514e"

def country_ranking(totals,cells):
    table = regional.size_and_density(totals, cells).reset_index()
    table.insert(1, "name", table["country"].map(COUNTRY_NAMES))
    table["rank_by_total"] = table["hotspots_per_year"].rank(ascending=False).astype("int64")
    table["rank_by_density"] = table["hotspots_per_1000km2"].rank(ascending=False).astype("int64")
    columns = ["country", "name", "area_km2", "hotspots_per_year", "rank_by_total", "hotspots_per_1000km2", "rank_by_density", "fire_days_per_cell"]
    return table[columns].sort_values("rank_by_density").reset_index(drop=True)

def peak_month(totals):
    by_month = totals.groupby("month")["hotspots"].sum()
    month = int(by_month.idxmax())
    return descriptive.MONTH_NAMES[month - 1], round(by_month.max() / by_month.sum() * 100, 1)
    
def dry_season_share(totals,months=None):
    if months is None:
        months = regional.DRY_MONTHS
    in_season = totals.loc[totals["month"].isin(months), "hotspots"].sum()
    return round(in_season / totals["hotspots"].sum() * 100, 1)

def alert_results(natural,model_column,threshold,score_column="risk_score",high_from=5):
    rows = []
    for name, alert in [("ML model (logistic regression)", natural[model_column] >= threshold), ("Fire Risk Score: High", natural[score_column] >= high_from)]:
        row = {"method": name}
        row.update(evaluation.alert_metrics(natural["fire"], alert))
        rows.append(row)
    return pd.DataFrame(rows)
    
def make_kpis(totals,ranking,alerts,test_years):
    n_years = totals["year"].nunique()
    month, month_share = peak_month(totals)
    by_total = ranking.sort_values("rank_by_total").iloc[0]
    by_density = ranking.sort_values("rank_by_density").iloc[0]
    model = alerts.iloc[0]
    return [
        {"label": f"Hotspots {totals['year'].min()}-{totals['year'].max()}", "value": f"{totals['hotspots'].sum() / 1e6:.1f} M", "note": f"{totals['hotspots'].sum() / n_years / 1000:,.0f}k per year"},
        {"label": "Most hotspots (total)", "value": by_total["name"], "note": f"{by_total['hotspots_per_year'] / 1000:,.0f}k per year"},
        {"label": "Most hotspots (per km²)", "value": by_density["name"], "note": f"{by_density['hotspots_per_1000km2']:,.0f} per 1,000 km² per year"},
        {"label": "Peak month", "value": month, "note": f"{month_share:.0f}% of all hotspots"},
        {"label": f"ML recall / F1 ({test_years})", "value": f"{model['recall']:.2f} / {model['f1']:.2f}", "note": f"precision {model['precision']:.2f}, alerts on {model['alert_share_pct']:.0f}% of days"},
    ]

def write_insights(ranking,alerts,by_country,history_check,dry_share_pct):
    by_total = ranking.sort_values("rank_by_total").iloc[0]
    by_density = ranking.sort_values("rank_by_density").iloc[0]
    lowest = ranking.sort_values("rank_by_density").iloc[-1]
    model, score = alerts.iloc[0], alerts.iloc[1]
    best = by_country.sort_values("recall").iloc[-1]
    worst = by_country.sort_values("recall").iloc[0]

    insights = []
    insights.append(
        f"Size hides the real picture: {by_total['name']} has the most hotspots in total, but {by_density['name']} "
        f"burns the most for its area ({by_density['hotspots_per_1000km2']:,.0f} vs "
        f"{lowest['hotspots_per_1000km2']:,.0f} hotspots per 1,000 km² per year in {lowest['name']}).")
    insights.append(
        f"Fire is seasonal: {dry_share_pct:.0f}% of all hotspots fall in January-April, the dry season, "
        f"when the soil is dry and it has hardly rained for a week.")
    insights.append(
        f"Machine learning helps only a little over simple rules: on 2024-2025 the logistic regression reaches "
        f"F1 {model['f1']:.2f} (catches {model['recall']:.0%} of fires, {model['precision']:.0%} of alerts correct), "
        f"the Fire Risk Score F1 {score['f1']:.2f} ({score['recall']:.0%}, {score['precision']:.0%}). "
        f"The score is much easier to explain.")
    insights.append(
        f"One model does not fit every country: it catches {best['recall']:.0%} of fires in {COUNTRY_NAMES[best['country']]} "
        f"but only {worst['recall']:.0%} in {COUNTRY_NAMES[worst['country']]}, where many fires happen after rain "
        f"or outside the dry season.")
    insights.append(
        f"Where it burned before, it burns again: the 20% of cells with the most past fires had "
        f"{history_check['history_pct']:.0f}% of the {history_check['year']} dry-season fire days, against "
        f"{history_check['weather_pct']:.0f}% for the 20% with the riskiest weather. That is why the model also uses each cell's fire history.")
    return insights
    
def draw_kpis(fig,kpis,top=0.93,height=0.1):
    width = 0.98 / len(kpis)
    for number, kpi in enumerate(kpis):
        ax = fig.add_axes([0.01 + number * width, top - height, width - 0.01, height])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#f4f3f0")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.text(0.05, 0.78, kpi["label"], fontsize=9, color=INK, transform=ax.transAxes)
        ax.text(0.05, 0.38, kpi["value"], fontsize=17, fontweight="bold", color="#0b0b0b", transform=ax.transAxes)
        ax.text(0.05, 0.1, kpi["note"], fontsize=8, color=INK, transform=ax.transAxes)

def draw_ranking(ax,ranking):
    ax.axis("off")
    rows = []
    for row in ranking.itertuples():
        rows.append([row.name, f"{row.hotspots_per_year / 1000:,.0f}k", str(row.rank_by_total), f"{row.hotspots_per_1000km2:,.0f}", str(row.rank_by_density), f"{row.fire_days_per_cell:.1f}"])
    table = ax.table(cellText=rows, colLabels=["Country", "Hotspots\nper year", "Rank", "Per 1,000\nkm²", "Rank", "Fire days\nper cell"],loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#e6e4df")
        if row == 0:
            cell.set_facecolor("#f4f3f0")
            cell.set_text_props(fontweight="bold", color=INK)
    ax.set_title("2. Fair ranking: per km², not total", loc="left", fontsize=11)
    
def draw_season(ax,seasonal):
    for country in COUNTRY_NAMES:
        part = seasonal[seasonal["country"] == country]
        ax.plot(part["month"], part["hotspots_per_1000km2"], color=COUNTRY_COLOURS[country], linewidth=2, label=COUNTRY_NAMES[country])
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([m[0] for m in descriptive.MONTH_NAMES])
    ax.set_ylabel("Hotspots per 1,000 km²")
    ax.grid(color="#e6e4df", linewidth=0.5)
    ax.legend(frameon=False, fontsize=8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_title("3. When: every country burns in Jan-Apr", loc="left", fontsize=11)

def draw_map(ax,points):
    (south, west), (north, east) = hotspot_map.bounds_for()
    ax.hexbin(points["longitude"], points["latitude"], gridsize=90, bins="log", mincnt=1, cmap=hotspot_map.FIRE_COLOURS, extent=(west, east, south, north), linewidths=0)
    hotspot_map.draw_borders(ax, list(COUNTRY_NAMES.keys()))
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("1. Where: hotspot density", loc="left", fontsize=11)
    
def draw_model(ax,by_country):
    order = by_country.sort_values("recall")
    labels = [COUNTRY_NAMES[c] for c in order["country"]]
    ax.barh(labels, order["recall"], color="#eb6834", height=0.6, label="Recall")
    ax.barh(labels, order["precision"], color="#2a78d6", height=0.3, label="Precision")
    for y, value in enumerate(order["recall"]):
        ax.text(value, y, f" {value:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_title("4. Can we predict it? Same model, every country", loc="left", fontsize=11)
    
def draw_insights(ax,insights):
    ax.axis("off")
    text = ""
    for number, sentence in enumerate(insights, start=1):
        text += f"{number}. {sentence}\n\n"
    ax.text(0, 1, text, va="top", fontsize=9, color="#0b0b0b", wrap=True, transform=ax.transAxes)
    ax.set_title("5. What we learned", loc="left", fontsize=11)
    
def make_dashboard(kpis,ranking,seasonal,points,by_country,insights,title):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=15)
    draw_kpis(fig, kpis)

    grid = fig.add_gridspec(2, 3, left=0.04, right=0.98, top=0.78, bottom=0.05, hspace=0.3, wspace=0.25, width_ratios=[1, 1.15, 1.15])
    draw_map(fig.add_subplot(grid[:, 0]), points)
    draw_ranking(fig.add_subplot(grid[0, 1]), ranking)
    draw_season(fig.add_subplot(grid[0, 2]), seasonal)
    draw_model(fig.add_subplot(grid[1, 1]), by_country)
    insights_ax = fig.add_subplot(grid[1, 2])
    draw_insights(insights_ax, insights)
    fig.text(0.01, 0.01, "Data: NASA FIRMS (VIIRS), Copernicus ERA5-Land, ESA WorldCover. " "Risk estimates for a student research project, not official fire warnings.", fontsize=8, color=INK)
    return fig

def save_png(fig,name="dashboard"):
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
    
def kpi_cards_html(kpis):
    cards = ""
    for kpi in kpis:
        cards += (f'<div class="card"><div class="label">{html.escape(kpi["label"])}</div>'
                  f'<div class="value">{html.escape(kpi["value"])}</div>'
                  f'<div class="note">{html.escape(kpi["note"])}</div></div>')
    return f'<div class="cards">{cards}</div>'

def ranking_html(ranking):
    table = ranking.drop(columns="country").rename(columns={
        "name": "Country", "area_km2": "Area (km²)", "hotspots_per_year": "Hotspots per year",
        "rank_by_total": "Rank (total)", "hotspots_per_1000km2": "Per 1,000 km²", "rank_by_density": "Rank (per km²)",
        "fire_days_per_cell": "Fire days per cell"})
    return table.to_html(index=False, border=0, classes="ranking", float_format=lambda x: f"{x:,.1f}")
    
def dashboard_html(title,kpis,ranking,figures,images,insights):
    parts = []
    first = True
    for heading, fig in figures:
        plotly_js = "cdn" if first else False
        parts.append(f"<section><h2>{html.escape(heading)}</h2>{fig.to_html(full_html=False, include_plotlyjs=plotly_js)}</section>")
        first = False
    for heading, file_name in images:
        parts.append(f'<section><h2>{html.escape(heading)}</h2><img src="{file_name}" alt="{html.escape(heading)}"></section>')

    items = ""
    for sentence in insights:
        items += f"<li>{html.escape(sentence)}</li>"

    style = """
        body { font-family: sans-serif; color: #0b0b0b; background: #ffffff; max-width: 1200px; margin: 0 auto; padding: 16px; }
        h1 { font-size: 24px; } h2 { font-size: 17px; color: #52514e; margin-top: 28px; }
        .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
        .card { background: #f4f3f0; border-radius: 8px; padding: 12px; }
        .label, .note { font-size: 13px; color: #52514e; } .value { font-size: 24px; font-weight: bold; margin: 6px 0; }
        table.ranking { border-collapse: collapse; width: 100%; font-size: 14px; }
        table.ranking th, table.ranking td { padding: 6px 8px; border-bottom: 1px solid #e6e4df; text-align: right; }
        table.ranking th:first-child, table.ranking td:first-child { text-align: left; }
        section { overflow-x: auto; } img { max-width: 100%; } li { margin-bottom: 8px; line-height: 1.4; }
        .footer { font-size: 12px; color: #52514e; margin-top: 32px; }
    """
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wildfire risk dashboard</title><style>{style}</style></head>
<body>
<h1>{html.escape(title)}</h1>
{kpi_cards_html(kpis)}
<section><h2>What we learned</h2><ol>{items}</ol></section>
<section><h2>Fair ranking: per km², not total</h2>{ranking_html(ranking)}</section>
{''.join(parts)}
<p class="footer">Data: NASA FIRMS (VIIRS), Copernicus ERA5-Land, ESA WorldCover.
Risk estimates for a student research project, not official fire warnings.</p>
</body></html>"""

def save_html(page,name="dashboard"):
    path = config.FIGURES_DIR / f"{name}.html"
    path.write_text(page, encoding="utf-8")
    return path