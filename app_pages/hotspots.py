import streamlit as st 
from app_pages import common
from visualization import app_charts,interactive 

common.check_data()
countries,year,month=common.sidebar_filters()
monthly=common.load_monthly_country()

st.title("Where and when do fires burn?")
st.caption(common.describe_filters(countries, year, month))

summary = common.summary_for(countries, year, month)
cell_table = summary["cell_table"]
by_country = summary["by_country"]

n_years = summary["n_years"]
area = cell_table["area_km2"].sum()
top = by_country.iloc[0]
columns = st.columns(4)
columns[0].metric("Hotspots", f"{int(cell_table['hotspots'].sum()):,}")
columns[1].metric("Cell-days with fire", f"{int(cell_table['fire_days'].sum()):,}")
columns[2].metric("Hotspots per 1,000 km² per year", f"{cell_table['hotspots'].sum() / area * 1000 / n_years:,.1f}")
columns[3].metric("Most per km²", top["name"], f"{top['hotspots_per_1000km2'] / n_years:,.0f} per 1,000 km² per year", delta_color="off")

st.subheader("Hotspots per grid cell (0.1°, about 11 km)")
if cell_table["hotspots"].sum() == 0:
    st.info("No hotspots for these filters - try the dry season (January-April).")
else:
    st.plotly_chart(common.cell_map_for(countries, year, month, "hotspots", "Hotspots", True, 620), width="stretch")
    st.caption("Each dot is one grid cell; the colour uses a log scale so that cells with a few hotspots stay visible.")
    
st.subheader("Trend over time")
measure = st.radio("Measure", ["Per 1,000 km² (fair between countries)", "Total hotspots"], horizontal=True)
column = "hotspots_per_1000km2" if measure.startswith("Per") else "hotspots"
fig = interactive.plot_monthly(monthly, column, countries=countries, title="Click a country in the legend to hide it")
st.plotly_chart(app_charts.highlight_year(fig, year), width="stretch")

left, right = st.columns(2)
with left:
    years = common.YEARS if year is None else [year]
    seasonal = interactive.seasonal_by_country(monthly[monthly["year"].isin(years)])
    title = "Average year" if year is None else f"Months of {year}"
    st.plotly_chart(interactive.plot_seasonal(seasonal, "hotspots_per_1000km2", countries=countries, title=title),width="stretch")
with right:
    st.markdown("**Countries for these filters**")
    country_table = by_country[["name", "hotspots", "hotspots_per_1000km2", "fire_days_per_cell"]].rename(columns={"name": "Country", "hotspots": "Hotspots", "hotspots_per_1000km2": "Per 1,000 km²","fire_days_per_cell": "Fire days per cell"})
    st.dataframe(country_table, hide_index=True, width="stretch")
    st.caption("Sorted by hotspots per 1,000 km²: a large country has more hotspots simply because it is large.")
    
st.subheader("Download the data behind this page")
tag = common.file_tag(countries, year, month)
cell_columns = ["grid_id", "latitude", "longitude", "country", "land_cover_dominant", "hotspots", "fire_days"]
left, right = st.columns(2)
with left:
    common.download_csv(by_country, "Countries (CSV)", f"hotspots_by_country_{tag}.csv")
with right:
    common.download_csv(cell_table[cell_columns], "Grid cells (CSV)", f"hotspots_by_cell_{tag}.csv")