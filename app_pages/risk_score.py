import streamlit as st
from app_pages import common 
from analysis import risk_score
from visualization import app_charts

common.check_data()
countries,year,month=common.read_filters()
cells=common.load_cells()
cell_month=common.load_cell_month()

st.title("Fire Risk Score")
st.caption(common.describe_filters(countries, year, month))

with st.expander("How the score works: 5 simple rules, 0-7 points", expanded=False):
    st.dataframe(risk_score.SCORE_RULES, hide_index=True, width="stretch")
    st.markdown("**Low** 0-2 points · **Medium** 3-4 points · **High** 5-7 points. "
                "The point thresholds were chosen by comparing the score with past hotspots (2020-2025).")

selection = app_charts.filter_cell_month(cell_month, cells, countries, year, month)
cell_table = app_charts.per_cell(selection, cells)

left, right = st.columns(2)
with left:
    st.subheader("Risk: days scored High")
    st.plotly_chart(app_charts.plot_cell_map(cell_table, "high_share_pct", "Days scored High (%)", height=520), width="stretch")
with right:
    st.subheader("What happened: days with fire")
    if cell_table["fire_days"].sum() == 0:
        st.info("No fire for these filters.")
    else:
        st.plotly_chart(app_charts.plot_cell_map(cell_table, "fire_days", "Days with fire", log_colour=True, height=520), width="stretch")
        
left, right = st.columns([3, 2])
with left:
    table = app_charts.monthly_risk_vs_fire(selection)
    st.plotly_chart(app_charts.plot_risk_vs_fire(table, "High-risk days and fire days follow the same season"), width="stretch")
with right:
    st.markdown("**Cells by their average score**")
    check = app_charts.level_check(cell_table)
    st.dataframe(check.rename(columns={"level": "Level", "cells": "Cells", "fire_days": "Fire days", "share_of_cells_pct": "% of cells", "share_of_fire_days_pct": "% of fire days"}), hide_index=True, width="stretch")
    high = check[check["level"] == "High"].iloc[0]
    st.caption(f"High cells are {high['share_of_cells_pct']:.0f}% of the area but had "
               f"{high['share_of_fire_days_pct']:.0f}% of the fire days. "
               "Weather explains *when* fires happen better than *where*: see the risk maps in the report.")