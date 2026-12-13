import cv2
import pandas as pd
import streamlit as st

from config.settings import ALLOWED_IMAGE_EXT, OUTPUT_IMAGES
from detection.carnivore_alert import alert_html
from detection.image_detection import ImageError, analyze_image, decode_image, encode_png
from ui import components as ui
from ui.state import get_detector, get_settings, get_species_db, record_result

MAX_MB = 50


def render():
    ui.page_header("🖼️", "Image Detection", "Upload a photo. Every animal is boxed, named and classified by diet.")
    detector, err = get_detector()
    if not ui.model_banner(detector, err):
        return
    cfg = get_settings()
    up = st.file_uploader("Drag and drop an image here, or browse", type=ALLOWED_IMAGE_EXT, key="img_up",
                          help="JPG, JPEG, PNG or WEBP")
    with st.expander("Detection settings"):
        c1, c2 = st.columns(2)
        conf = c1.slider("Confidence threshold", 0.05, 0.95, float(cfg["confidence"]), 0.05, key="img_conf")
        imgsz = c2.select_slider("Inference size (px)", [320, 480, 640, 800, 960, 1280],
                                 value=int(cfg["imgsz"]) if int(cfg["imgsz"]) in [320, 480, 640, 800, 960, 1280] else 640,
                                 key="img_sz")
    if up is not None and up.size > MAX_MB * 1024 * 1024:
        st.error(f"This file is {up.size / 1e6:.0f} MB. Please use an image under {MAX_MB} MB.")
        up = None
    if up is not None and st.button("Analyse image", type="primary", key="img_go"):
        with st.spinner("Detecting animals..."):
            try:
                original = decode_image(up.getvalue())
                res = analyze_image(detector, get_species_db(), original, up.name, conf, imgsz, cfg["iou"])
            except ImageError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Processing failed: {exc}")
            else:
                res.update(original=original, name=up.name)
                st.session_state["image_result"] = res
                record_result(res["summary"], "Image")
                OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
                (OUTPUT_IMAGES / f"annotated_{up.name.rsplit('.', 1)[0]}.png").write_bytes(encode_png(res["annotated"]))
                ui.show_alert_popup(res["alert"])
    res = st.session_state.get("image_result")
    if not res:
        ui.note("Upload an image and press <b>Analyse image</b>. Detection results appear here.")
        return
    s = res["summary"]
    ui.section("Original vs AI detection")
    ui.legend()
    left, right = st.columns(2)
    left.markdown('<div class="panel-label">Original image</div>', unsafe_allow_html=True)
    left.image(cv2.cvtColor(res["original"], cv2.COLOR_BGR2RGB), width="stretch")
    right.markdown('<div class="panel-label">AI detection result</div>', unsafe_allow_html=True)
    right.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB), width="stretch")
    if s["total_animals"] == 0:
        st.info("No animal detected. Try lowering the confidence threshold in Detection settings.")
    elif res["low_confidence"]:
        st.warning("All detections are low-confidence (under 50%). Treat the results with caution.")
    ui.section("Results")
    ui.stat_row([("Total animals", s["total_animals"], "green", ""),
                 ("Carnivores", s["carnivores"], "red", "highlighted RED"),
                 ("Herbivores", s["herbivores"], "blue", ""), ("Omnivores", s["omnivores"], "blue", ""),
                 ("Avg. confidence", f"{s['avg_confidence'] * 100:.0f}%", "green", "")])
    st.markdown("")
    ui.alert_banner(res["alert"])
    if s["animals"]:
        ui.section("Species-wise counts")
        df = pd.DataFrame(s["animals"])
        table = df.groupby(["species", "diet"]).agg(count=("species", "size"),
                                                    avg_confidence=("confidence", "mean")).reset_index()
        table["avg_confidence"] = (table["avg_confidence"] * 100).round(1).astype(str) + "%"
        st.dataframe(table, hide_index=True, width="stretch")
    ui.section("Downloads")
    d1, _ = st.columns([1, 2])
    d1.download_button("Download annotated image", encode_png(res["annotated"]),
                       f"annotated_{res['name'].rsplit('.', 1)[0]}.png", "image/png", type="primary", width="stretch")
    _, jpg = cv2.imencode(".jpg", res["annotated"])
    ui.report_downloads(s, "img", jpg.tobytes())
