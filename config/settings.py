"""Central configuration: paths, colours, default settings."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_NAME = "Animal Detection AI"
PROJECT_TAGLINE = "Wildlife intelligence: detect, classify and flag carnivores"
VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_IMAGES = OUTPUT_DIR / "images"
OUTPUT_VIDEOS = OUTPUT_DIR / "videos"
OUTPUT_REPORTS = OUTPUT_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
STYLES_PATH = BASE_DIR / "ui" / "styles.css"
SPECIES_DB_PATH = CONFIG_DIR / "species_database.json"
DB_PATH = DATA_DIR / "history.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"
USER_SETTINGS_PATH = DATA_DIR / "settings.json"

# Weights produced by training/train.py. The app prefers these.
CUSTOM_WEIGHTS = WEIGHTS_DIR / "best.pt"
TRAINING_RESULTS_JSON = WEIGHTS_DIR / "training_results.json"
TRAINING_ARTIFACTS_DIR = WEIGHTS_DIR / "training_artifacts"
# Explicitly labelled FALLBACK only (generic COCO model, NOT custom trained).
FALLBACK_WEIGHTS_NAME = "yolo11n.pt"
FALLBACK_WEIGHTS = WEIGHTS_DIR / FALLBACK_WEIGHTS_NAME

# COCO classes that are animals (used only to filter the fallback model).
COCO_ANIMAL_IDS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep",
                   19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe"}

# Colours are BGR for OpenCV drawing.
RED_BGR = (40, 40, 230)       # carnivores
BLUE_BGR = (255, 140, 30)     # herbivores + omnivores (renders as blue)
GRAY_BGR = (150, 150, 150)    # species with unknown diet (not counted)
DIET_COLORS_HEX = {"carnivore": "#e5484d", "herbivore": "#2f8cff",
                   "omnivore": "#7cc4ff", "unknown": "#8a8f98"}

ALLOWED_IMAGE_EXT = ["jpg", "jpeg", "png", "webp"]
ALLOWED_VIDEO_EXT = ["mp4", "avi", "mov", "mkv"]

DEFAULT_SETTINGS = {
    "confidence": 0.40,
    "iou": 0.50,
    "imgsz": 640,
    "frame_stride": 1,        # 1 = analyse every frame
    "min_track_hits": 3,      # frames before a track counts as a unique animal
    "alert_cooldown": 8.0,    # seconds between live/video alert pop-ups
    "tracker": "bytetrack.yaml",
    "max_output_width": 1920,
}


def ensure_dirs() -> None:
    for d in (WEIGHTS_DIR, DATA_DIR, OUTPUT_IMAGES, OUTPUT_VIDEOS, OUTPUT_REPORTS):
        d.mkdir(parents=True, exist_ok=True)


def load_user_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    try:
        if USER_SETTINGS_PATH.exists():
            settings.update(json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return settings


def save_user_settings(settings: dict) -> None:
    ensure_dirs()
    USER_SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")
