"""Mode 3: live webcam detection (real OpenCV capture, no fake feed)."""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

from analytics.statistics import build_summary
from detection.animal_classifier import SpeciesDatabase
from detection.carnivore_alert import AlertManager
from detection.drawing import draw_detections, draw_hud
from models.tracker import UniqueAnimalTracker


class CameraError(RuntimeError):
    pass


def _backend():
    return cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY


def list_cameras(max_index: int = 5) -> list[int]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
        finally:
            cap.release()
    return found


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(index), _backend())
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"Camera {index} could not be opened. Check that it is connected, "
                          "not used by another app, and that Windows camera privacy allows desktop apps.")
    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise CameraError(f"Camera {index} opened but returned no image.")
    return cap


class LiveProcessor:
    """Holds tracker, alert state and FPS for one live session."""

    def __init__(self, detector, db: SpeciesDatabase, conf=0.4, imgsz=640, iou=0.5, min_hits=3,
                 cooldown=8.0, tracker_cfg="bytetrack.yaml"):
        self.detector, self.db = detector, db
        self.conf, self.imgsz, self.iou, self.tracker_cfg = conf, imgsz, iou, tracker_cfg
        self.tracker = UniqueAnimalTracker(min_hits)
        self.alerts = AlertManager(cooldown)
        self.start = time.monotonic()
        self.fps, self._last = 0.0, time.monotonic()
        self.frames = 0
        detector.reset_tracker()

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        now = time.monotonic()
        dets = self.db.enrich(self.detector.track(frame, conf=self.conf, imgsz=self.imgsz,
                                                  iou=self.iou, tracker=self.tracker_cfg))
        ev = self.tracker.update(dets, now - self.start)
        carn_now = [d.display_name for d in dets if d.diet == "carnivore"]
        new_carn = sum(1 for tid in ev["new"] if self.tracker.diet_of(self.tracker.tracks[tid]) == "carnivore")
        alert = self.alerts.check(carn_now, new_carn, "Live Camera", now)
        dt = now - self._last
        self._last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
        self.frames += 1
        uc = self.tracker.unique_counts()
        vis = draw_detections(frame, dets)
        vis = draw_hud(vis, [f"FPS: {self.fps:0.1f}", f"CARNIVORES visible: {len(carn_now)}"], len(carn_now))
        info = {"fps": self.fps, "visible": len(dets), "carnivores_visible": len(carn_now),
                "unique_total": uc["total"], "unique_carnivores": uc["carnivore"],
                "species": uc["species"], "alert": alert}
        return vis, info

    def finalize(self, source_name: str = "webcam") -> dict:
        return build_summary("Live Camera", source_name, self.tracker.animal_records(),
                             self.detector.label, time.monotonic() - self.start,
                             extra={"frames_processed": self.frames})
