import streamlit as st

from analytics import charts
from analytics.statistics import build_summary
from ui import components as ui
from ui.state import get_db


def render():
    ui.page_header("📊", "Analytics & Reports", "Charts and downloadable reports for any analysis.")
    db = get_db()
    sessions = db.list_sessions()
    opts = ["Latest analysis", "A saved session", "All history"]
    src = st.radio("Data source", opts, horizontal=True)
    summary = None
    if src == "Latest analysis":
        summary = st.session_state.get("last_summary")
        if summary is None:
            ui.note("No analysis in this session yet. Run a detection, or pick another source.")
            return
    elif src == "A saved session":
        if sessions.empty:
            ui.note("History is empty.")
            return
        sid = st.selectbox("Session", sessions["id"].tolist(),
                           format_func=lambda i: f"#{i}  -  " + " | ".join(
                               str(x) for x in sessions.loc[sessions["id"] == i, ["created_at", "mode", "source_name"]].iloc[0]))
        summary = db.get_session_summary(int(sid))
    else:
        det = db.get_detections()
        if det.empty:
            ui.note("History is empty.")
            return
        animals = [{"species": r.species, "diet": r.diet, "confidence": r.confidence, "track_id": r.track_id,
                    "first_ts": r.first_ts, "last_ts": r.last_ts} for r in det.itertuples()]
        summary = build_summary("All history", f"{len(sessions)} sessions", animals)
    if summary is None:
        st.error("Could not load that session.")
        return
    animals = summary["animals"]
    ui.stat_row([("Animals", summary["total_animals"], "green", ""), ("Carnivores", summary["carnivores"], "red", ""),
                 ("Herbivores", summary["herbivores"], "blue", ""), ("Omnivores", summary["omnivores"], "blue", ""),
                 ("Avg. confidence", f"{summary['avg_confidence'] * 100:.0f}%", "green", "")])
    st.markdown("")
    a, b = st.columns(2)
    a.plotly_chart(charts.species_bar(animals), width="stretch")
    b.plotly_chart(charts.diet_pie(animals), width="stretch")
    c, d = st.columns(2)
    c.plotly_chart(charts.carnivore_bar(animals), width="stretch")
    d.plotly_chart(charts.confidence_hist(animals), width="stretch")
    if summary.get("timeline"):
        st.plotly_chart(charts.video_timeline(summary["timeline"]), width="stretch")
    ui.section("Reports")
    ui.report_downloads(summary, "an")
