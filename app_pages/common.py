from pathlib import Path
import pandas as pd 
import streamlit as st
import json
from visualization import app_charts

APP_DIR = Path(__file__).resolve().parent.parent / "data" / "app"

APP_FILES = ["cells.parquet", "monthly_country.parquet", "cell_month.parquet", "fire_model.json"]

COUNTRY_NAMES = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

FILTER_DEFAULTS = {"countries": list(COUNTRY_NAMES.keys()), "year": "All years", "month": "All months"}

@st.cache_data
def load_cells():
    return pd.read_parquet(APP_DIR/"cells.parquet")

@st.cache_data
def load_monthly_country():
    return pd.read_parquet(APP_DIR/"monthly_country.parquet")

@st.cache_data
def load_cell_month():
    return pd.read_parquet(APP_DIR/"cell_month.parquet")

@st.cache_data
def load_model():
    return json.loads((APP_DIR / "fire_model.json").read_text(encoding="utf-8"))

def check_data():
    missing = []
    for name in APP_FILES:
        if not (APP_DIR / name).exists():
            missing.append(name)
    if len(missing) > 0:
        st.error(f"Missing app data: {', '.join(missing)}. Run `python scripts/build_app_data.py` "
                 "and `python scripts/train_model.py` first.")
        st.stop()
    try:
        load_cells()
        load_monthly_country()
        load_cell_month()
        load_model()
    except Exception as error:
        st.error(f"The app data could not be read ({type(error).__name__}: {error}). Make the files again with `python scripts/build_app_data.py` and `python scripts/train_model.py`.")
        st.stop()

@st.cache_data
def summary_for(countries,year,month):
    selection = app_charts.filter_cell_month(load_cell_month(), load_cells(), list(countries), year, month)
    cell_table = app_charts.per_cell(selection, load_cells())
    return {
        "cell_table": cell_table,
        "by_country": app_charts.country_summary(cell_table),
        "monthly_risk": app_charts.monthly_risk_vs_fire(selection),
        "n_years": int(selection["year"].nunique()),
    }

@st.cache_data
def cell_map_for(countries,year,month,column,label,log_colour,height):
    cell_table = summary_for(countries, year, month)["cell_table"]
    return app_charts.plot_cell_map(cell_table, column, label, log_colour=log_colour, height=height)
    
def keep_filter_values():
    for key in FILTER_DEFAULTS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
            
def reset_filters():
    for key, default in FILTER_DEFAULTS.items():
        st.session_state[key] = default
        
def sidebar_filters():
    for key, default in FILTER_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default
    st.sidebar.title("Filters")
    st.sidebar.multiselect("Countries", options=list(COUNTRY_NAMES.keys()), format_func=lambda code: COUNTRY_NAMES[code], key="countries")
    st.sidebar.selectbox("Year", options=["All years"] + YEARS, key="year")
    st.sidebar.selectbox("Month", options=["All months"] + MONTHS, key="month")
    st.sidebar.button("Reset filters", on_click=reset_filters)
    return read_filters()

def read_filters():
    countries = st.session_state.get("countries", FILTER_DEFAULTS["countries"])
    year = st.session_state.get("year", "All years")
    month = st.session_state.get("month", "All months")

    if len(countries) == 0:
        st.warning("Choose at least one country in the sidebar (or press Reset filters).")
        st.stop()

    year_value = None if year == "All years" else int(year)
    month_value = None if month == "All months" else MONTHS.index(month) + 1
    return tuple(sorted(countries)), year_value, month_value

def describe_filters(countries,year,month):
    if len(countries) == len(COUNTRY_NAMES):
        where = "all five countries"
    else:
        where = ", ".join(COUNTRY_NAMES[c] for c in countries)
    when = "2020-2025" if year is None else str(year)
    if month is not None:
        when = f"{MONTHS[month - 1]} of {when}" if year is None else f"{MONTHS[month - 1]} {year}"
    return f"{where} · {when}"

def file_tag(countries,year,month):
    where = "all" if len(countries) == len(COUNTRY_NAMES) else "-".join(countries)
    when = "2020-2025" if year is None else str(year)
    if month is not None:
        when += "-" + MONTHS[month - 1]
    return f"{where}_{when}"
    
def download_csv(table,label,file_name):
    st.download_button(label, data=table.to_csv(index=False).encode("utf-8"), file_name=file_name, mime="text/csv", icon=":material/download:")