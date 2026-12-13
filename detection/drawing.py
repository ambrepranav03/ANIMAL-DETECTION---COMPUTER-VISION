"""OpenCV drawing: RED boxes for carnivores, BLUE for everything else."""
from __future__ import annotations

import cv2
import numpy as np

from config.settings import BLUE_BGR, GRAY_BGR, RED_BGR


def color_for(diet: str) -> tuple[int, int, int]:
    if diet == "carnivore":
        return RED_BGR
    if diet in ("herbivore", "omnivore"):
        return BLUE_BGR
    return GRAY_BGR


def make_label(det) -> str:
    name = getattr(det, "display_name", None) or det.class_name
    label = f"{name.upper()} | {det.confidence * 100:.1f}%"
    if det.track_id is not None:
        label += f" | ID: {int(det.track_id):02d}"
    return label


def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    """Return a copy of *frame* with one coloured box per animal only."""
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(max(h, w) / 450)))
    scale = max(0.5, max(h, w) / 1600)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = color_for(det.diet)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = make_label(det)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
        ly = y1 - 6 if y1 - th - base - 6 > 0 else y1 + th + base + 6
        top = max(0, ly - th - base - 4)
        right = min(w - 1, x1 + tw + 10)
        cv2.rectangle(out, (x1, top), (right, min(h - 1, ly + 2)), color, -1)
        cv2.putText(out, label, (x1 + 4, ly - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return out


def draw_hud(frame: np.ndarray, lines: list[str], carnivores: int = 0) -> np.ndarray:
    """Small translucent status panel (top-left) for video/live output."""
    out = frame
    h, w = out.shape[:2]
    scale = max(0.5, max(h, w) / 1800)
    pad = int(10 * scale) + 4
    line_h = int(28 * scale) + 4
    box_w = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t in lines)) + 2 * pad
    box_h = line_h * len(lines) + pad
    overlay = out.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    for i, text in enumerate(lines):
        color = RED_BGR if (carnivores and text.startswith("CARNIVORES")) else (255, 255, 255)
        cv2.putText(out, text, (8 + pad, 8 + pad + line_h * i + int(10 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return out
