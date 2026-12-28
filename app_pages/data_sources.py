import streamlit as st
from app_pages import common

st.title("Three data sources, one grid")
st.markdown(
    "This project joins three free Earth-observation datasets on a common grid of **0.1° cells** "
    "(about 11 × 11 km) and **days** (UTC), for 2020-2025 and five mainland Southeast Asian countries: "
    "Cambodia, Laos, Myanmar, Thailand and Vietnam."
)

columns = st.columns(3)
with columns[0]:
    st.subheader("🔥 NASA FIRMS")
    st.markdown(
        "**Question:** where and when was there a fire?\n\n"
        "- Active-fire hotspots from the **VIIRS** sensor (375 m pixels)\n"
        "- Latitude, longitude, time, confidence, fire radiative power (FRP)\n"
        "- Only vegetation fires are kept (no volcanoes, gas flares or offshore points)\n"
        "- A cell-day is labelled **fire = 1** if it has at least one hotspot\n\n"
        "[firms.modaps.eosdis.nasa.gov](https://firms.modaps.eosdis.nasa.gov)"
    )
with columns[1]:
    st.subheader("🌡️ ERA5-Land")
    st.markdown(
        "**Question:** what was the weather like?\n\n"
        "- Hourly reanalysis from Copernicus / ECMWF, 0.1° grid\n"
        "- Temperature, rain, soil moisture, wind\n"
        "- Turned into daily values: max temperature, rain over the last 7 days, "
        "consecutive dry days, mean wind, mean soil moisture\n\n"
        "[cds.climate.copernicus.eu](https://cds.climate.copernicus.eu)"
    )
with columns[2]:
    st.subheader("🛰️ ESA WorldCover")
    st.markdown(
        "**Question:** what covers the ground?\n\n"
        "- Land-cover map at **10 m**, 11 classes (2021)\n"
        "- Grouped into forest, grassland, cropland and other\n"
        "- For each cell: the share of each group and the dominant one\n\n"
        "[esa-worldcover.org](https://esa-worldcover.org)"
    )

st.subheader("How they are joined")
st.markdown(
    "1. Every hotspot is moved to the centre of its 0.1° cell, the same cell as the ERA5-Land weather.\n"
    "2. Weather is joined on (cell, day); land cover is joined on the cell, because it does not change daily.\n"
    "3. Days without a hotspot get **fire = 0**. For the machine-learning model, non-fire days close to a fire "
    "(1 cell, 1 day) are left out of the training sample.\n"
    "4. The machine-learning model also gets the **fire history** of each cell: its number of fire days in the "
    "previous year, which is already known on 1 January.\n"
    "5. The app reads small summary files made by `scripts/build_app_data.py`, not the full 3 GB dataset."
)

st.subheader("Limitations")
st.markdown(
    "- A hotspot is a hot pixel seen from space: it can be crop burning, not only a forest fire, "
    "and clouds or smoke can hide fires.\n"
    "- Weather is the same day's weather, so the score is a **risk estimate**, not a forecast.\n"
    "- Only five mainland countries are covered; island Southeast Asia has a different fire season."
)