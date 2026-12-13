import time

import streamlit as st

from detection.carnivore_alert import alert_html
from detection.live_detection import CameraError, LiveProcessor, list_cameras, open_camera
from ui import components as ui
from ui.state import get_detector, get_settings, get_species_db, record_result


def _stats(ph, info, fps_on=True):
    cards = [("FPS", f"{info['fps']:.1f}", "green", ""), ("Visible now", info["visible"], "blue", ""),
             ("Carnivores visible", info["carnivores_visible"], "red", ""),
             ("Unique animals", info["unique_total"], "green", "this session"),
             ("Unique carnivores", info["unique_carnivores"], "red", "this session")]
    with ph.container():
        ui.stat_row(cards)


def render():
    ui.page_header("📷", "Live Camera", "Real-time detection from your webcam with tracking and carnivore alerts.")
    detector, err = get_detector()
    if not ui.model_banner(detector, err):
        return
    cfg, ss = get_settings(), st.session_state
    for k, v in (("live_running", False), ("live_paused", False), ("live_proc", None), ("cameras", [0]),
                 ("live_summary", None), ("live_last", None)):
        ss.setdefault(k, v)

    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 1])
    cam = c1.selectbox("Camera", ss["cameras"], format_func=lambda i: f"Camera {i}", key="cam_idx",
                       disabled=ss["live_running"])
    conf = c2.slider("Detection confidence", 0.05, 0.95, float(cfg["confidence"]), 0.05, key="live_conf")
    imgsz = c3.select_slider("Inference size", [320, 480, 640, 800], value=480, key="live_sz")
    if c4.button("Scan cameras", disabled=ss["live_running"], width="stretch"):
        with st.spinner("Scanning for cameras..."):
            found = list_cameras()
        if found:
            ss["cameras"] = found
            st.rerun()
        st.error("No camera found. Connect a webcam, close other apps that use it, and check Windows "
                 "Settings > Privacy > Camera.")

    b1, b2, b3 = st.columns(3)
    start = b1.button("Start Camera", type="primary", disabled=ss["live_running"], width="stretch")
    stop = b2.button("Stop Camera", disabled=not ss["live_running"], width="stretch")
    pause = b3.button("Resume" if ss["live_paused"] else "Pause", disabled=not ss["live_running"], width="stretch")

    if start:
        ss["live_proc"] = LiveProcessor(detector, get_species_db(), conf, imgsz, cfg["iou"],
                                        cfg["min_track_hits"], cfg["alert_cooldown"], cfg["tracker"])
        ss.update(live_running=True, live_paused=False, live_summary=None, live_last=None)
    if pause:
        ss["live_paused"] = not ss["live_paused"]
    if stop:
        ss["live_running"] = False
        proc = ss["live_proc"]
        if proc is not None:
            summary = proc.finalize(f"webcam {cam}")
            ss["live_summary"] = summary
            if summary["total_animals"]:
                record_result(summary, "Live Camera")
            ss["live_proc"] = None

    ui.legend()
    stats_ph, alert_ph, frame_ph = st.empty(), st.empty(), st.empty()
    proc = ss["live_proc"]

    if ss["live_running"] and proc is not None:
        proc.conf, proc.imgsz = conf, imgsz
        if ss["live_paused"]:
            ui.note("Paused. Press <b>Resume</b> to continue. Tracking counts are kept.")
            if ss["live_last"] is not None:
                frame_ph.image(ss["live_last"], channels="BGR", width="stretch")
            return
        cap, fails, alert_until, shown = None, 0, 0.0, False
        try:
            cap = open_camera(cam)
            while ss["live_running"] and not ss["live_paused"]:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        raise CameraError("The camera stopped delivering frames.")
                    time.sleep(0.03)
                    continue
                fails = 0
                vis, info = proc.process(frame)
                ss["live_last"] = vis
                frame_ph.image(vis, channels="BGR", width="stretch", output_format="JPEG")
                if proc.frames % 3 == 1:
                    _stats(stats_ph, info)
                if info["alert"] is not None:
                    alert_ph.markdown(alert_html(info["alert"]), unsafe_allow_html=True)
                    alert_until, shown = time.time() + 6, True
                    st.toast("Carnivore detected!", icon="⚠️")
                elif shown and time.time() > alert_until:
                    alert_ph.empty()
                    shown = False
        except CameraError as exc:
            ss["live_running"] = False
            ss["live_proc"] = None
            st.error(str(exc))
        except Exception as exc:
            ss["live_running"] = False
            st.error(f"Live detection failed: {exc}")
        finally:
            if cap is not None:
                cap.release()
        return

    summary = ss["live_summary"]
    if summary is None:
        ui.note("Press <b>Start Camera</b>. Use <b>Scan cameras</b> first if you have several. "
                "Press <b>Stop Camera</b> to save the session to history.")
        return
    ui.section("Last live session")
    ui.stat_row([("Unique animals", summary["total_animals"], "green", ""),
                 ("Unique carnivores", summary["carnivores"], "red", ""),
                 ("Species", summary["unique_species"], "blue", ""),
                 ("Duration", f"{summary['processing_seconds']:.0f}s", "green", "")])
    if summary["total_animals"] == 0:
        st.info("No animals were detected in this session, so nothing was saved.")
    else:
        st.markdown("")
        ui.report_downloads(summary, "live")
