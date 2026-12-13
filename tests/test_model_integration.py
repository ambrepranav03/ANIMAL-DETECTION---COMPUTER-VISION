"""Real-model tests. Skipped automatically if weights/network are unavailable."""
import cv2
import numpy as np
import pytest

from detection.animal_classifier import SpeciesDatabase
from detection.image_detection import analyze_image
from detection.video_detection import process_video

try:
    from models.detector import AnimalDetector
    DETECTOR = AnimalDetector()
except Exception as exc:  # pragma: no cover
    DETECTOR, WHY = None, str(exc)

pytestmark = pytest.mark.skipif(DETECTOR is None, reason="model weights unavailable")


def _animal_image():
    from pathlib import Path
    for p in Path(__file__).parent.glob("data/*.jpg"):
        return cv2.imread(str(p))
    pytest.skip("put any photo of a dog/cat/horse etc. at tests/data/sample.jpg to run this test")


def test_model_loads_once_and_reports_status():
    assert len(DETECTOR.class_names) > 0
    assert DETECTOR.is_fallback in (True, False)


def test_blank_image_no_animals():
    res = analyze_image(DETECTOR, SpeciesDatabase(), np.full((480, 640, 3), 127, np.uint8))
    assert res["summary"]["total_animals"] == 0 and res["alert"] is None


def test_real_photo_pipeline_and_forced_carnivore_mapping(tmp_path):
    img = _animal_image()
    db = SpeciesDatabase()
    res = analyze_image(DETECTOR, db, img, conf=0.25)
    assert res["summary"]["total_animals"] >= 1
    assert res["summary"]["carnivores"] == 0           # a dog is an omnivore -> no false alert
    # Force whatever was detected to be a carnivore in a COPY of the mapping, to prove red + alert path
    for d in res["detections"]:
        db.lookup(d.class_name)["diet"] = "carnivore"
    res2 = analyze_image(DETECTOR, db, img, conf=0.25)
    assert res2["alert"] is not None and res2["summary"]["carnivores"] >= 1
