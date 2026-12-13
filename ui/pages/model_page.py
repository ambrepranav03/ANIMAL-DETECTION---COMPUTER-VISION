import json
import platform

import pandas as pd
import streamlit as st

from config.settings import TRAINING_ARTIFACTS_DIR, TRAINING_RESULTS_JSON
from ui import components as ui
from ui.state import get_detector, get_species_db


def render():
    ui.page_header("🧠", "Model Information", "What model is running, what it can recognise, and how it was trained.")
    detector, err = get_detector()
    if detector is None:
        st.error(f"Model not available. {err}")
        st.markdown("Train the model (README, *Model training*) or connect to the internet so the fallback baseline can download.")
        return
    db = get_species_db()
    if detector.is_fallback:
        ui.note("<b>FALLBACK baseline.</b> This is the generic COCO-pretrained YOLO11n model, <b>not</b> a custom-trained model. "
                "It is only a stand-in until you run <code>training/train.py</code>.", warn=True)
    else:
        ui.note("<b>Custom-trained weights loaded.</b>")
    ui.stat_row([("Weights", detector.weights_path.name, "green", str(detector.weights_path.parent.name) + "/"),
                 ("Classes", len(detector.class_names), "blue", "recognisable by this model"),
                 ("Device", str(detector.model.device) if hasattr(detector.model, "device") else "cpu", "green", "")])
    ui.section("Recognised classes and dietary mapping")
    rows = []
    for cid, name in detector.class_names.items():
        sp = db.lookup(name)
        rows.append({"class id": cid, "model class": name, "mapped species": sp["common_name"] if sp else "(not in species DB)",
                     "diet": sp["diet"] if sp else "unknown"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    miss = db.unmapped_classes(detector.class_names.values())
    if miss:
        st.warning("These model classes are missing from config/species_database.json and are drawn grey and not counted: " + ", ".join(miss))
    ui.section("Training results")
    if TRAINING_RESULTS_JSON.exists():
        res = json.loads(TRAINING_RESULTS_JSON.read_text(encoding="utf-8"))
        m = res.get("metrics", {})
        ui.stat_row([("Precision", f"{m.get('precision', 0):.3f}", "green", ""), ("Recall", f"{m.get('recall', 0):.3f}", "green", ""),
                     ("mAP50", f"{m.get('mAP50', 0):.3f}", "blue", ""), ("mAP50-95", f"{m.get('mAP50-95', 0):.3f}", "blue", "")])
        st.caption(f"Base: {res.get('base_model')}  |  epochs: {res.get('epochs')}  |  dataset: {res.get('data')}  |  split evaluated: {res.get('eval_split')}")
        for fname in ("results.png", "confusion_matrix_normalized.png", "confusion_matrix.png", "PR_curve.png"):
            p = TRAINING_ARTIFACTS_DIR / fname
            if p.exists():
                st.image(str(p), caption=fname, width="stretch")
    else:
        ui.note("No training results found. They appear here after <code>python training/train.py</code> completes "
                "(loss curves, precision, recall, mAP and confusion matrix).", warn=True)
    ui.section("Architecture")
    st.markdown("1. **Detection**: YOLO11 (Ultralytics / PyTorch) outputs boxes and species classes.\n"
                "2. **Species classification**: the class predicted by the trained detector.\n"
                "3. **Diet mapping**: `config/species_database.json` (not the model).\n"
                "4. **Tracking**: ByteTrack IDs, with a min-hits filter so each animal is counted once.\n"
                "5. **Alerts**: event-based carnivore alerts with cooldown.")
    import cv2, torch, ultralytics
    st.caption(f"Python {platform.python_version()} | ultralytics {ultralytics.__version__} | torch {torch.__version__} | OpenCV {cv2.__version__} | streamlit {st.__version__}")
