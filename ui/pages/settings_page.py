import streamlit as st

from config.settings import DEFAULT_SETTINGS, OUTPUT_DIR, save_user_settings
from ui import components as ui
from ui.state import get_settings, reload_detector


def render():
    ui.page_header("⚙️", "Settings", "Defaults used by all detection modes. Saved to data/settings.json.")
    cfg = get_settings()
    c1, c2 = st.columns(2)
    cfg["confidence"] = c1.slider("Default confidence threshold", 0.05, 0.95, float(cfg["confidence"]), 0.05)
    cfg["iou"] = c2.slider("NMS IoU threshold", 0.1, 0.9, float(cfg["iou"]), 0.05)
    opts = [320, 480, 640, 800, 960, 1280]
    cfg["imgsz"] = c1.select_slider("Default inference size (px)", opts, value=cfg["imgsz"] if cfg["imgsz"] in opts else 640)
    cfg["frame_stride"] = c2.number_input("Video: analyse every Nth frame", 1, 30, int(cfg["frame_stride"]))
    cfg["min_track_hits"] = c1.number_input("Frames before a track counts as a unique animal", 1, 30, int(cfg["min_track_hits"]))
    cfg["alert_cooldown"] = c2.slider("Alert cool-down (seconds)", 1.0, 60.0, float(cfg["alert_cooldown"]), 1.0)
    cfg["tracker"] = c1.selectbox("Tracker", ["bytetrack.yaml", "botsort.yaml"], index=0 if cfg["tracker"] == "bytetrack.yaml" else 1)
    cfg["max_output_width"] = c2.select_slider("Max processed-video width (px)", [960, 1280, 1920, 3840], value=cfg["max_output_width"] if cfg["max_output_width"] in [960, 1280, 1920, 3840] else 1920)
    a, b, c = st.columns(3)
    if a.button("Save settings", type="primary", width="stretch"):
        save_user_settings(cfg)
        st.success("Settings saved.")
    if b.button("Reset to defaults", width="stretch"):
        st.session_state["settings"] = dict(DEFAULT_SETTINGS)
        save_user_settings(DEFAULT_SETTINGS)
        st.rerun()
    if c.button("Reload model", width="stretch"):
        reload_detector()
        st.success("Model cache cleared. It reloads on next use.")
    ui.section("Storage")
    st.caption(f"Processed images, videos and reports are written to: {OUTPUT_DIR}")
    if st.button("Delete processed output files"):
        n = 0
        for f in OUTPUT_DIR.rglob("*"):
            if f.is_file() and f.name != ".gitkeep":
                f.unlink()
                n += 1
        st.success(f"Deleted {n} files.")
