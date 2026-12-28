import pandas as pd
import streamlit as st 
from app_pages import common
from analysis import risk_score
from models import model_file
from visualization import app_charts 

LEVEL_COLOURS = {"Low": "#2a78d6", "Medium": "#eda100", "High": "#b8302f"}

WEATHER_INPUTS = {
    "temp_max_c": ("Max temperature (°C)", 10.0, 45.0, 0.5),
    "rainfall_7d_mm": ("Rain over the last 7 days (mm)", 0.0, 300.0, 1.0),
    "dry_days": ("Dry days in a row (rain < 1 mm)", 0.0, 120.0, 1.0),
    "wind_speed_kmh": ("Mean wind speed (km/h)", 0.0, 40.0, 0.5),
    "soil_moisture": ("Soil moisture (m³/m³)", 0.05, 0.60, 0.01),
}
LANDCOVER_INPUTS = {
    "forest_pct": ("Forest (% of the cell)", 0.0, 100.0, 1.0),
    "grassland_pct": ("Grassland / shrubland (%)", 0.0, 100.0, 1.0),
    "cropland_pct": ("Cropland (%)", 0.0, 100.0, 1.0),
}
HISTORY_INPUTS = {
    "past_fire_days": ("Days with fire in this cell last year", 0.0, 150.0, 1.0),
}

common.check_data()
model=common.load_model()

st.title("Try the model: fire risk for one place and day")

def use_example():
    example = model["examples"][st.session_state["example"]]
    for feature, value in example.items():
        st.session_state[feature] = float(value)

if "temp_max_c" not in st.session_state:
    st.session_state["example"] = list(model["examples"].keys())[0]
    use_example()

st.selectbox("Start from a typical day (2024-2025 data), then move the sliders", options=list(model["examples"].keys()), key="example", on_change=use_example)

left, right = st.columns(2)
with left:
    st.markdown("**Weather**")
    for feature, (label, low, high, step) in WEATHER_INPUTS.items():
        st.slider(label, min_value=low, max_value=high, step=step, key=feature)
with right:
    st.markdown("**Land cover of the 11 km cell**")
    for feature, (label, low, high, step) in LANDCOVER_INPUTS.items():
        st.slider(label, min_value=low, max_value=high, step=step, key=feature)
    st.markdown("**Fire history of the cell**")
    for feature, (label, low, high, step) in HISTORY_INPUTS.items():
        st.slider(label, min_value=low, max_value=high, step=step, key=feature)

values = {}
for feature in model["features"]:
    values[feature] = st.session_state[feature]

landcover_total = values["forest_pct"] + values["grassland_pct"] + values["cropland_pct"]
if landcover_total > 100:
    st.error(f"Forest + grassland + cropland = {landcover_total:.0f}%. They are shares of one cell, "
             "so together they cannot be more than 100%.")
    st.stop()
with right:
    st.caption(f"Other land (built-up, water, bare): {100 - landcover_total:.0f}%")
      
if values["dry_days"] >= 7 and values["rainfall_7d_mm"] >= 7:
    st.warning(f"{values['dry_days']:.0f} dry days in a row means less than 1 mm of rain on each of the last 7 days, but the rain over the last 7 days is {values['rainfall_7d_mm']:.0f} mm. Check these two inputs.")
unusual = []
for feature, (low, high) in model.get("ranges", {}).items():
    if values[feature] < low or values[feature] > high:
        unusual.append(f"{app_charts.FEATURE_LABELS[feature].lower()} ({values[feature]:g}; usual {low:g}-{high:g})")
if len(unusual) > 0:
    st.warning("Rare values, outside what the model saw in 98% of the training days: " + "; ".join(unusual) + ". The result is less reliable.")
    
probability = model_file.fire_probability(model, values)
level = model_file.probability_level(probability, model["levels"]["medium_from"], model["levels"]["high_from"])

shares = {"forest": values["forest_pct"], "grassland": values["grassland_pct"], "cropland": values["cropland_pct"], "other": 100 - landcover_total}
row = pd.DataFrame([dict(values, land_cover_dominant=max(shares, key=shares.get))])
scored = risk_score.add_risk_score(row)
points = int(scored["risk_score"].iloc[0])
score_level = str(risk_score.risk_level(scored["risk_score"])[0])

st.divider()
left, middle, right = st.columns(3)
with left:
    st.markdown("**Machine-learning model**")
    st.markdown(f"<h2 style='color:{LEVEL_COLOURS[level]}; margin:0'>{level} risk</h2>", unsafe_allow_html=True)
    shown = "below 1%" if probability < 0.01 else f"{probability:.0%}"
    st.caption(f"Model output: {shown}. Medium from {model['levels']['medium_from']:.0%}, "
               f"High from {model['levels']['high_from']:.0%}.")
with middle:
    st.markdown("**Fire Risk Score (5 rules)**")
    st.markdown(f"<h2 style='color:{LEVEL_COLOURS[score_level]}; margin:0'>{score_level} risk</h2>", unsafe_allow_html=True)
    st.caption(f"{points} of 7 points. Medium from 3, High from 5.")
with right:
    results = model["test_results"]
    st.markdown("**How reliable is it?**")
    st.caption(f"On random days of {model['tested_on'][0]}-{model['tested_on'][-1]}, a High alert caught "
               f"{results['recall']:.0%} of the fires, and {results['precision']:.0%} of High alerts had a fire.")

if level != score_level:
    st.info("The model and the score disagree here. They use the same information in different ways: "
            "the score adds points at fixed limits, the model weighs every value smoothly.")
    
rows = model_file.contributions(model, values)
st.plotly_chart(app_charts.plot_contributions(rows), width="stretch")

def describe(row):
    side = "high" if row["value"] > row["average"] else "low"
    return f"{side} {app_charts.FEATURE_LABELS[row['feature']].lower()}"

ups = [r for r in sorted(rows, key=lambda r: r["contribution"], reverse=True) if r["contribution"] > 0.1]
downs = [r for r in sorted(rows, key=lambda r: r["contribution"]) if r["contribution"] < -0.1]
sentence = ""
if len(ups) > 0:
    sentence += "Raises the risk most: " + ", ".join(describe(r) for r in ups[:2]) + ". "
if len(downs) > 0:
    sentence += "Lowers it most: " + ", ".join(describe(r) for r in downs[:2]) + "."
if sentence != "":
    st.markdown(sentence)
    
result = dict(values)
result.update({"model_output": round(probability, 4), "model_level": level, "score_points": points, "score_level": score_level})
common.download_csv(pd.DataFrame([result]), "This result (CSV)", "fire_risk_result.csv")

with st.expander("Limits of this model - read before using the result", expanded=True):
    recall = model["recall_by_country"]
    st.markdown(
        f"- **The output is not a true probability.** On average the model says {results['mean_predicted_pct']:.1f}% "
        f"while fire really happened on {results['actual_fire_rate_pct']:.1f}% of cell-days: read it as a ranking "
        "(higher = riskier), which is why the page shows levels.\n"
        f"- **It works better in some countries:** a High alert caught {recall['KHM']:.0%} of fires in Cambodia "
        f"but only {recall['VNM']:.0%} in Vietnam, where many fires follow rain or burn outside the dry season.\n"
        "- **Weather, land cover and last year's fires only.** Many fires are lit by people (crop and land clearing): "
        "the model sees how often a cell burned last year, but not who lights the fires or why.\n"
        f"- **Trained on {model['trained_on'][0]}-{model['trained_on'][-1]}** in five mainland countries; "
        "it has not been tested anywhere else.")