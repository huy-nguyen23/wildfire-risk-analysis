import os 
import sys 
from pathlib import Path
import streamlit as st 

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("MAP_KEY", "not-needed-for-the-app")

from app_pages import common

st.set_page_config(page_title="Wildfire Risk - Southeast Asia", page_icon="🔥", layout="wide")

common.keep_filter_values()

pages = [
    st.Page("app_pages/hotspots.py", title="Hotspots", icon="🔥", default=True),
    st.Page("app_pages/risk_score.py", title="Fire Risk Score", icon="🌡️"),
    st.Page("app_pages/predict.py", title="Try the model", icon="🧮"),
    st.Page("app_pages/data_sources.py", title="Data sources", icon="🛰️"),
]
page = st.navigation(pages)
page.run()
st.sidebar.caption("Hotspots: NASA FIRMS (VIIRS). Weather: ERA5-Land. Land cover: ESA WorldCover.")