"""Drawing, tracking, alerts, reports and the video/live pipelines (no model needed)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import BLUE_BGR, RED_BGR
from detection.animal_classifier import SpeciesDatabase
from detection.carnivore_alert import AlertManager, alert_html, build_alert, pluralize
from detection.drawing import draw_detections, make_label
from detection.live_detection import LiveProcessor
from detection.video_detection import VideoError, process_video
from models.detector import Detection
from models.tracker import UniqueAnimalTracker
from reports.export_csv import to_csv_bytes
from reports.export_json import to_json_bytes
from reports.export_pdf import to_pdf_bytes
from analytics.statistics import build_summary

DB = SpeciesDatabase()


def det(name, conf=0.9, tid=None, box=(20, 20, 120, 120)):
    return DB.enrich([Detection(box, name, conf, tid)])[0]


# ---------- drawing ----------
def test_label_format_matches_spec():
    assert make_label(det("tiger", 0.964, 3)) == "TIGER | 96.4% | ID: 03"
    assert make_label(det("deer", 0.932)) == "DEER | 93.2%"


def _count_color(img, bgr, tol=10):
    return int((np.abs(img.astype(int) - np.array(bgr)).max(axis=2) <= tol).sum())


def test_carnivore_red_others_blue_only_on_box():
    frame = np.full((400, 600, 3), 60, np.uint8)
    out = draw_detections(frame, [det("lion", box=(20, 50, 200, 300)), det("deer", box=(300, 50, 500, 300))])
    assert _count_color(out, RED_BGR) > 100 and _count_color(out, BLUE_BGR) > 100
    assert (out[350:, :] == frame[350:, :]).all()            # not tinted outside boxes
    only_blue = draw_detections(frame, [det("elephant"), det("boar")])
    assert _count_color(only_blue, RED_BGR) == 0             # no false carnivore colour
    assert (frame == 60).all()                               # input not modified


# ---------- tracker ----------
def test_unique_counting_and_species_counts():
    tr = UniqueAnimalTracker(min_hits=3)
    for i in range(10):
        tr.update([det("lion", 0.9, 1), det("deer", 0.8, 2)], i * 0.1)
    for i in range(10, 13):                                    # lion leaves, returns with same ID
        tr.update([det("deer", 0.8, 2)], i * 0.1)
    tr.update([det("lion", 0.9, 1)], 1.4)
    tr.update([det("tiger", 0.9, 9)], 1.5)                      # one-frame blip: never confirmed
    uc = tr.unique_counts()
    assert uc["total"] == 2 and uc["carnivore"] == 1 and uc["herbivore"] == 1
    assert uc["species"] == {"Lion": 1, "Deer": 1}
    assert len(tr.animal_records()) == 2


def test_species_vote_is_majority():
    tr = UniqueAnimalTracker(min_hits=1)
    for name in ["lion", "lion", "leopard"]:
        tr.update([det(name, 0.9, 5)], 0)
    assert tr.name_of(tr.confirmed()[0]) == "Lion"


def test_untracked_detections_are_ignored_by_unique_counter():
    tr = UniqueAnimalTracker(1)
    tr.update([det("lion", 0.9, None)], 0)
    assert tr.unique_counts()["total"] == 0


# ---------- alerts ----------
def test_alert_content_and_none_for_no_carnivores():
    a = build_alert(["Tiger", "Tiger", "Lion", "Leopard"], "Image")
    assert a.total == 4 and a.subtitle == "4 Carnivorous Animals Identified"
    assert a.species_lines()[0] == "2 Tigers"
    html = alert_html(a)
    assert "CARNIVORE DETECTED!" in html and "Image" in html
    assert build_alert([], "Image") is None
    assert "NO CARNIVORES DETECTED" in alert_html(None)
    assert pluralize("Wolf", 2) == "Wolves" and pluralize("Fox", 3) == "Foxes"


def test_alert_cooldown_no_per_frame_spam():
    am = AlertManager(cooldown=5)
    fired = [am.check(["Lion"], 1 if t == 0 else 0, "Live", now=t) for t in range(0, 4)]
    assert fired[0] is not None and all(f is None for f in fired[1:])
    assert am.check(["Lion"], 1, "Live", now=2) is None          # new animal during cooldown: held back
    assert am.check(["Lion"], 0, "Live", now=6) is not None       # fires once cooldown passes
    assert am.check(["Lion"], 0, "Live", now=7) is None
    assert AlertManager(5).check(["Lion"], 0, "Live", now=0) is None   # not new -> no alert


# ---------- reports ----------
def _summary():
    animals = [{"species": "Lion", "diet": "carnivore", "confidence": 0.9, "track_id": 1, "first_ts": 2.0, "last_ts": 8.0},
               {"species": "Deer", "diet": "herbivore", "confidence": 0.8, "track_id": 2, "first_ts": 1.0, "last_ts": 4.0}]
    return build_summary("Video", "a.mp4", animals, "m", 3.2)


def test_reports_contain_required_fields():
    s = _summary()
    csv = to_csv_bytes(s).decode()
    assert "Carnivores" in csv and "Lion" in csv and "Analysis date" in csv
    js = json.loads(to_json_bytes(s))
    assert js["carnivores"] == 1 and js["unique_species"] == 2 and js["carnivore_timestamps"][0]["first_seen_s"] == 2.0
    pdf = to_pdf_bytes(s)
    assert pdf.startswith(b"%PDF") and len(pdf) > 1500
    assert to_pdf_bytes(build_summary("Image", "x", [], "m", 0)).startswith(b"%PDF")   # empty report ok


# ---------- video + live pipelines with a scripted detector ----------
class ScriptedDetector:
    """Stands in for the neural net so the pipeline logic is tested deterministically."""
    label = "scripted test detector"
    is_fallback = False

    def __init__(self):
        self.n = 0
        self.resets = 0

    def reset_tracker(self):
        self.n, self.resets = 0, self.resets + 1

    def track(self, frame, **kw):
        self.n += 1
        out = [Detection((10, 10, 100, 100), "lion", 0.9, 1)]
        if self.n <= 20:
            out.append(Detection((150, 10, 250, 100), "deer", 0.8, 2))
        if self.n == 5:
            out.append(Detection((10, 150, 80, 200), "tiger", 0.5, 7))   # single-frame blip
        return out


def _make_video(path, frames=30, size=(320, 240), fps=15):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), (i * 5) % 255, np.uint8))
    w.release()


def test_video_processes_every_frame_and_counts_unique(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _make_video(src, 30)
    prog = []
    res = process_video(ScriptedDetector(), DB, src, dst, min_hits=3, progress_cb=lambda f, m: prog.append(f))
    s = res["summary"]
    assert res["frames"] == 30 and dst.exists() and dst.stat().st_size > 0
    cap = cv2.VideoCapture(str(dst))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30                       # complete output video
    cap.release()
    assert s["total_animals"] == 2 and s["carnivores"] == 1 and s["herbivores"] == 1   # blip ignored
    assert s["species_counts"] == {"Lion": 1, "Deer": 1}
    assert s["carnivore_timestamps"][0]["species"] == "Lion"
    assert s["video_info"]["frames"] == 30 and s["processing_seconds"] >= 0
    assert prog and prog[-1] == 1.0


def test_video_stride_still_writes_all_frames(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _make_video(src, 30)
    d = ScriptedDetector()
    res = process_video(d, DB, src, dst, stride=3, min_hits=2)
    assert res["frames"] == 30 and d.n == 10


def test_corrupted_video_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoError):
        process_video(ScriptedDetector(), DB, bad, tmp_path / "o.mp4")


def test_live_processor_unique_counts_alert_and_fps():
    proc = LiveProcessor(ScriptedDetector(), DB, min_hits=3, cooldown=100)
    alerts = 0
    for _ in range(15):
        vis, info = proc.process(np.zeros((240, 320, 3), np.uint8))
        alerts += info["alert"] is not None
    assert vis.shape == (240, 320, 3)
    assert info["unique_carnivores"] == 1 and info["unique_total"] == 2 and info["fps"] > 0
    assert alerts == 1                                           # one event, not 15
    summary = proc.finalize()
    assert summary["mode"] == "Live Camera" and summary["carnivores"] == 1


# ---------- error handling ----------
def test_missing_weights_without_fallback_gives_clear_error(tmp_path):
    from models.detector import AnimalDetector, ModelNotFoundError
    with pytest.raises(ModelNotFoundError, match="not found"):
        AnimalDetector(tmp_path / "nope.pt", allow_fallback=False)


def test_unavailable_camera_gives_clear_error():
    from detection.live_detection import CameraError, open_camera
    with pytest.raises(CameraError):
        open_camera(97)
