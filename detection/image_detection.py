"""Mode 1: still-image detection."""
from __future__ import annotations

import time

import cv2
import numpy as np

from analytics.statistics import build_summary
from detection.animal_classifier import SpeciesDatabase
from detection.carnivore_alert import build_alert
from detection.drawing import draw_detections


class ImageError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageError("The file could not be decoded as an image. It may be corrupted or unsupported.")
    return img


def analyze_image(detector, db: SpeciesDatabase, image_bgr: np.ndarray, source_name: str = "image",
                  conf: float = 0.4, imgsz: int = 640, iou: float = 0.5) -> dict:
    t0 = time.time()
    dets = db.enrich(detector.predict(image_bgr, conf=conf, imgsz=imgsz, iou=iou))
    annotated = draw_detections(image_bgr, dets)
    animals = [{"species": d.display_name, "species_key": d.species_key, "diet": d.diet,
                "confidence": round(d.confidence, 4), "track_id": None, "first_ts": None,
                "last_ts": None, "bbox": [round(v, 1) for v in d.bbox]} for d in dets]
    summary = build_summary("Image", source_name, animals, detector.label, time.time() - t0)
    carnivores = [d.display_name for d in dets if d.diet == "carnivore"]
    return {"annotated": annotated, "detections": dets, "summary": summary,
            "alert": build_alert(carnivores, "Image"),
            "low_confidence": bool(dets) and max(d.confidence for d in dets) < 0.5}


def encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ImageError("Could not encode the processed image.")
    return buf.tobytes()
