"""Animal Detection AI - Streamlit entry point.  Run:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from config.settings import ASSETS_DIR, PROJECT_NAME, VERSION, ensure_dirs

st.set_page_config(page_title=PROJECT_NAME, page_icon="🐾", layout="wide", initial_sidebar_state="expanded")
ensure_dirs()

from ui import components as ui  # noqa: E402
from ui.pages import (analytics_page, dashboard, history_page, image_page, live_page,  # noqa: E402
                      model_page, settings_page, species_page, video_page)
from ui.state import get_detector  # noqa: E402

PAGES = {
    "🌿  Dashboard": dashboard.render,
    "🖼️  Image Detection": image_page.render,
    "🎞️  Video Detection": video_page.render,
    "📷  Live Camera": live_page.render,
    "📚  Species Explorer": species_page.render,
    "📊  Analytics & Reports": analytics_page.render,
    "🗂️  Detection History": history_page.render,
    "🧠  Model Information": model_page.render,
    "⚙️  Settings": settings_page.render,
}

ui.load_css()
with st.sidebar:
    logo = ASSETS_DIR / "logo.png"
    c1, c2 = st.columns([1, 3])
    if logo.exists():
        c1.image(str(logo), width=48)
    c2.markdown(f'<div class="brand"><div><div class="brand-title">{PROJECT_NAME}</div>'
                f'<div class="brand-sub">v{VERSION}</div></div></div>', unsafe_allow_html=True)
    st.markdown("")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
    st.markdown("---")
    detector, err = get_detector()
    if detector is None:
        st.markdown(ui.badge("Model: not loaded", "carnivore"), unsafe_allow_html=True)
    elif detector.is_fallback:
        st.markdown(ui.badge("Model: fallback baseline", "warn"), unsafe_allow_html=True)
    else:
        st.markdown(ui.badge("Model: custom trained", "ok"), unsafe_allow_html=True)

PAGES[page]()
