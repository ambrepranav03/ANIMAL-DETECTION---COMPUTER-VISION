import pandas as pd
import streamlit as st

from analytics import charts
from ui import components as ui
from ui.state import get_db, get_detector


def render():
    ui.page_header("🌿", "Dashboard", "Overview of everything detected across all saved sessions.")
    db = get_db()
    t = db.totals()
    detector, err = get_detector()
    ui.stat_row([("Total animals", t["animals"], "green", f"{t['sessions']} sessions"),
                 ("Carnivores", t["carnivore"], "red", ""), ("Herbivores", t["herbivore"], "blue", ""),
                 ("Omnivores", t["omnivore"], "blue", ""), ("Species detected", t["species"], "green", "")])
    st.markdown("")
    if detector is None:
        status, sub, acc = "Not loaded", (err or "")[:60], "red"
    elif detector.is_fallback:
        status, sub, acc = "Fallback", "generic COCO baseline, not custom trained", "blue"
    else:
        status, sub, acc = "Custom model", detector.weights_path.name, "green"
    ui.stat_row([("Current mode", st.session_state.get("last_mode", "Idle"), "green", "last analysis"),
                 ("Model status", status, acc, sub)])
    sessions, det = db.list_sessions(), db.get_detections()
    ui.section("Recent detection history")
    if sessions.empty:
        ui.note("No analyses yet. Open <b>Image Detection</b>, <b>Video Detection</b> or <b>Live Camera</b> to begin.")
        return
    show = sessions.head(8)[["id", "created_at", "mode", "source_name", "total_animals", "carnivores"]]
    st.dataframe(show, hide_index=True, width="stretch")
    a, b = st.columns(2)
    animals = det.rename(columns={"confidence": "confidence"}).to_dict("records")
    a.plotly_chart(charts.species_bar(animals), width="stretch")
    b.plotly_chart(charts.history_trend(sessions), width="stretch")
