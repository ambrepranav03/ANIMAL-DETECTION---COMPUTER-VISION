import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from analytics import charts
from analytics.statistics import fmt_ts
from config.settings import ALLOWED_VIDEO_EXT, OUTPUT_VIDEOS
from detection.carnivore_alert import build_alert
from detection.video_detection import VideoError, process_video
from ui import components as ui
from ui.state import get_detector, get_settings, get_species_db, record_result


def _downsample(tl, n=1500):
    if len(tl) <= n:
        return tl
    step = len(tl) / n
    return [tl[int(i * step)] for i in range(n)]


def render():
    ui.page_header("🎞️", "Video Detection",
                   "Every frame is analysed. Animals get tracking IDs so each one is counted once.")
    detector, err = get_detector()
    if not ui.model_banner(detector, err):
        return
    cfg = get_settings()
    up = st.file_uploader("Drag and drop a video here, or browse", type=ALLOWED_VIDEO_EXT, key="vid_up",
                          help="MP4, AVI, MOV or MKV (codec support depends on your OpenCV build)")
    with st.expander("Detection settings"):
        c1, c2, c3 = st.columns(3)
        conf = c1.slider("Confidence threshold", 0.05, 0.95, float(cfg["confidence"]), 0.05, key="vid_conf")
        imgsz = c2.select_slider("Inference size (px)", [320, 480, 640, 800, 960, 1280], value=640, key="vid_sz")
        stride = c3.number_input("Analyse every Nth frame", 1, 30, int(cfg["frame_stride"]), key="vid_stride",
                                 help="1 = every frame (most accurate). Higher = faster on CPU; boxes are "
                                      "held between analysed frames. All frames are still written to the output.")
    if up is not None:
        ui.section("Uploaded video preview")
        st.video(up.getvalue())
        st.caption(f"{up.name}  -  {up.size / 1e6:.1f} MB  (AVI/MKV may not preview in the browser but can still be processed)")
        if st.button("Process complete video", type="primary", key="vid_go"):
            _run(detector, up, cfg, conf, imgsz, int(stride))
    res = st.session_state.get("video_result")
    if not res:
        if up is None:
            ui.note("Upload a video, then press <b>Process complete video</b>.")
        return
    _show(res)


def _run(detector, up, cfg, conf, imgsz, stride):
    suffix = Path(up.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(up.getvalue())
        tmp.close()
        out = OUTPUT_VIDEOS / f"processed_{Path(up.name).stem}_{int(time.time())}.mp4"
        bar, status = st.progress(0.0), st.empty()

        def cb(frac, msg):
            bar.progress(min(max(frac, 0.0), 1.0))
            status.caption(msg)

        try:
            res = process_video(detector, get_species_db(), tmp.name, out, conf, imgsz, cfg["iou"], stride,
                                cfg["min_track_hits"], cfg["tracker"], cfg["max_output_width"], cb, up.name)
        except VideoError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
            return
        res["name"] = up.name
        st.session_state["video_result"] = res
        record_result(res["summary"], "Video")
        bar.empty()
        status.empty()
        s = res["summary"]
        carn = [a["species"] for a in s["animals"] if a["diet"] == "carnivore"]
        ui.show_alert_popup(build_alert(carn, "Video"))
    finally:
        try:
            os.unlink(tmp.name)      # uploaded media is not kept
        except OSError:
            pass


def _show(res):
    s, vi = res["summary"], res["summary"]["video_info"]
    ui.section("Processed video")
    ui.legend()
    st.video(str(res["output_path"]))
    if not res["browser_playable"]:
        st.warning("H.264 re-encoding was unavailable, so the browser preview may not play. Use the download button.")
    ui.section("Video analytics")
    ui.stat_row([("Unique animals", s["total_animals"], "green", "tracked IDs, counted once"),
                 ("Unique carnivores", s["carnivores"], "red", ""),
                 ("Species found", s["unique_species"], "blue", ""),
                 ("Avg. confidence", f"{s.get('avg_confidence_all_detections', 0) * 100:.0f}%", "green", "all detections"),
                 ("Processing time", f"{s['processing_seconds']:.0f}s", "green",
                  f"{vi['frames']} frames, {vi['duration_s']}s video")])
    st.markdown("")
    carn = [a["species"] for a in s["animals"] if a["diet"] == "carnivore"]
    ui.alert_banner(build_alert(carn, "Video"))
    if s["total_animals"] == 0:
        st.info("No animals were tracked in this video. Try lowering the confidence threshold.")
    t1, t2, t3 = st.tabs(["Timeline", "Species & timestamps", "Charts"])
    with t1:
        st.plotly_chart(charts.video_timeline(s.get("timeline", [])), width="stretch")
    with t2:
        if s["animals"]:
            df = pd.DataFrame(s["animals"])
            df["confidence"] = (df["confidence"] * 100).round(1).astype(str) + "%"
            df["first_seen"], df["last_seen"] = df["first_ts"].map(fmt_ts), df["last_ts"].map(fmt_ts)
            st.markdown("**Species-wise unique counts**")
            st.dataframe(pd.DataFrame(list(s["species_counts"].items()), columns=["species", "unique animals"]),
                         hide_index=True, width="stretch")
            if s["carnivore_timestamps"]:
                st.markdown("**Carnivore appearance timestamps**")
                ct = pd.DataFrame(s["carnivore_timestamps"])
                ct["first_seen"] = ct["first_seen_s"].map(fmt_ts)
                st.dataframe(ct[["species", "track_id", "first_seen"]], hide_index=True, width="stretch")
            st.markdown("**All detections (per tracked animal)**")
            st.dataframe(df[["track_id", "species", "diet", "confidence", "first_seen", "last_seen"]],
                         hide_index=True, width="stretch")
    with t3:
        a, b = st.columns(2)
        a.plotly_chart(charts.species_bar(s["animals"]), width="stretch")
        b.plotly_chart(charts.diet_pie(s["animals"]), width="stretch")
    ui.section("Downloads")
    d1, _ = st.columns([1, 2])
    path = Path(res["output_path"])
    if path.exists():
        d1.download_button("Download processed video", path.read_bytes(), path.name, "video/mp4",
                           type="primary", width="stretch")
    ui.report_downloads(s, "vid")
