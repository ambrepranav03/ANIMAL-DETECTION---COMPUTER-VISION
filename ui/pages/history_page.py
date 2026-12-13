import pandas as pd
import streamlit as st

from analytics import charts
from ui import components as ui
from ui.state import get_db


def render():
    ui.page_header("🗂️", "Detection History", "Every saved analysis. Uploaded media is never stored, only results.")
    db = get_db()
    sessions = db.list_sessions()
    if sessions.empty:
        ui.note("No saved sessions yet.")
        return
    st.dataframe(sessions.drop(columns=["session_uid"]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Export all records (CSV)", db.export_csv(), "detection_history.csv", "text/csv", width="stretch")
    ui.section("Open a past analysis")
    sid = st.selectbox("Session ID", sessions["id"].tolist())
    s = db.get_session_summary(int(sid))
    if s:
        ui.stat_row([("Animals", s["total_animals"], "green", s["mode"]), ("Carnivores", s["carnivores"], "red", ""),
                     ("Herbivores", s["herbivores"], "blue", ""), ("Omnivores", s["omnivores"], "blue", ""),
                     ("Species", s["unique_species"], "green", s["analysis_date"])])
        st.markdown("")
        if s["animals"]:
            st.dataframe(pd.DataFrame(s["animals"]).drop(columns=["bbox"], errors="ignore"), hide_index=True, width="stretch")
            st.plotly_chart(charts.species_bar(s["animals"]), width="stretch")
        ui.report_downloads(s, "hist")
    if st.button("Delete this session"):
        db.delete_session(int(sid))
        st.rerun()
    ui.section("Danger zone")
    ok = st.checkbox("I understand this permanently deletes ALL history")
    if st.button("Clear all detection history", disabled=not ok):
        db.clear_history()
        st.rerun()
