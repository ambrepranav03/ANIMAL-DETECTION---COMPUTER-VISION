"""Animal object detector (YOLO11 via Ultralytics). Loaded once, reused."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import (COCO_ANIMAL_IDS, CUSTOM_WEIGHTS, FALLBACK_WEIGHTS,
                             FALLBACK_WEIGHTS_NAME, WEIGHTS_DIR)


class ModelNotFoundError(RuntimeError):
    """Raised when no usable weights exist and the fallback cannot be fetched."""


@dataclass
class Detection:
    bbox: tuple
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    diet: str = "unknown"          # filled by SpeciesDatabase.enrich()
    species_key: str = ""
    display_name: str = ""


def ensure_fallback_weights() -> Path:
    """Download the generic COCO baseline (fallback only, NOT custom trained)."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if FALLBACK_WEIGHTS.exists():
        return FALLBACK_WEIGHTS
    from ultralytics.utils.downloads import attempt_download_asset
    path = Path(attempt_download_asset(str(FALLBACK_WEIGHTS)))
    if not path.exists():
        raise ModelNotFoundError("Could not download the fallback baseline weights.")
    return path


class AnimalDetector:
    """Wraps a YOLO model. Species names come from the model's own classes."""

    def __init__(self, weights_path: str | Path | None = None, allow_fallback: bool = True,
                 device: str | None = None):
        custom = Path(weights_path) if weights_path else CUSTOM_WEIGHTS
        if custom.exists():
            path, self.is_fallback = custom, False
        elif allow_fallback:
            try:
                path, self.is_fallback = ensure_fallback_weights(), True
            except Exception as exc:  # network failure, etc.
                raise ModelNotFoundError(
                    f"No trained weights at '{custom}' and the fallback baseline could not be "
                    f"downloaded ({exc}). Train a model (see README) or connect to the internet."
                ) from exc
        else:
            raise ModelNotFoundError(f"Trained weights not found at '{custom}'. See README > Model training.")
        from ultralytics import YOLO  # imported late: keeps start-up and tests light
        self.weights_path = Path(path)
        self.model = YOLO(str(path))
        self.device = device
        self.class_names: dict[int, str] = dict(self.model.names)
        self._class_filter = list(COCO_ANIMAL_IDS) if self.is_fallback else None

    @property
    def label(self) -> str:
        if self.is_fallback:
            return f"FALLBACK baseline ({FALLBACK_WEIGHTS_NAME}, generic COCO, not custom trained)"
        return f"Custom trained model ({self.weights_path.name})"

    # ------------------------------------------------------------------
    def _parse(self, result) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(clss)
        return [Detection(tuple(map(float, b)), self.class_names.get(int(c), str(c)), float(p), tid)
                for b, p, c, tid in zip(xyxy, confs, clss, ids)]

    def predict(self, frame: np.ndarray, conf: float = 0.4, imgsz: int = 640,
                iou: float = 0.5) -> list[Detection]:
        res = self.model.predict(frame, conf=conf, imgsz=imgsz, iou=iou, device=self.device,
                                 classes=self._class_filter, verbose=False)[0]
        return self._parse(res)

    def track(self, frame: np.ndarray, conf: float = 0.4, imgsz: int = 640, iou: float = 0.5,
              tracker: str = "bytetrack.yaml") -> list[Detection]:
        res = self.model.track(frame, persist=True, tracker=tracker, conf=conf, imgsz=imgsz,
                               iou=iou, device=self.device, classes=self._class_filter,
                               verbose=False)[0]
        return self._parse(res)

    def reset_tracker(self) -> None:
        """Start a fresh ByteTrack state (new video / new camera session)."""
        self.model.predictor = None
