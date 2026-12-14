from pathlib import Path
import pandas as pd 
import streamlit as st
import json

APP_DIR = Path(__file__).resolve().parent.parent / "data" / "app"

APP_FILES = ["cells.parquet", "monthly_country.parquet", "cell_month.parquet", "fire_model.json"]

COUNTRY_NAMES = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

DISCLAIMER = "Risk estimates from a student research project - not an official fire warning."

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
    for name in ["cells.parquet", "monthly_country.parquet", "cell_month.parquet"]:
        if not (APP_DIR / name).exists():
            missing.append(name)
    if len(missing) > 0:
        st.error(f"Missing app data: {', '.join(missing)}. Run `python scripts/build_app_data.py` first.")
        st.stop()
        
def read_filters():
    countries = st.session_state.get("countries", list(COUNTRY_NAMES.keys()))
    year = st.session_state.get("year", "All years")
    month = st.session_state.get("month", "All months")

    if len(countries) == 0:
        st.warning("Choose at least one country in the sidebar.")
        st.stop()

    year_value = None if year == "All years" else int(year)
    month_value = None if month == "All months" else MONTHS.index(month) + 1
    return countries, year_value, month_value

def describe_filters(countries,year,month):
    if len(countries) == len(COUNTRY_NAMES):
        where = "all five countries"
    else:
        where = ", ".join(COUNTRY_NAMES[c] for c in countries)
    when = "2020-2025" if year is None else str(year)
    if month is not None:
        when = f"{MONTHS[month - 1]} of {when}" if year is None else f"{MONTHS[month - 1]} {year}"
    return f"{where} · {when}"

def download_csv(table,label,file_name):
    st.download_button(label, data=table.to_csv(index=False).encode("utf-8"), file_name=file_name, mime="text/csv", icon=":material/download:")