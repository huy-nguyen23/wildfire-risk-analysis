import streamlit as st 
from app_pages import common
from visualization import app_charts,interactive 

common.check_data()
countries,year,month=common.read_filters()
cells=common.load_cells()
cell_month=common.load_cell_month()
monthly=common.load_monthly_country()

st.title("Where and when do fires burn?")
st.caption(common.describe_filters(countries, year, month))

selection=app_charts.filter_cell_month(cell_month,cells,countries,year,month)
cell_table=app_charts.per_cell(selection,cells)
by_country=app_charts.country_summary(cell_table)

n_years = selection["year"].nunique()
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
    st.plotly_chart(app_charts.plot_cell_map(cell_table, "hotspots", "Hotspots", log_colour=True), width="stretch")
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
    st.dataframe(
        by_country[["name", "hotspots", "hotspots_per_1000km2", "fire_days_per_cell"]].rename(columns={
            "name": "Country", "hotspots": "Hotspots", "hotspots_per_1000km2": "Per 1,000 km²",
            "fire_days_per_cell": "Fire days per cell"}),
        hide_index=True, width="stretch",
    )
    st.caption("Sorted by hotspots per 1,000 km²: a large country has more hotspots simply because it is large.")