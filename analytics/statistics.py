"""Build the standard summary dict used by UI, database and reports."""
from __future__ import annotations

from collections import Counter
from datetime import datetime

import numpy as np

from config.settings import PROJECT_NAME


def build_summary(mode: str, source_name: str, animals: list[dict], model_label: str = "",
                  processing_seconds: float = 0.0, extra: dict | None = None) -> dict:
    """*animals*: one dict per unique animal (image: per detection; video/live: per track)."""
    diet = Counter(a["diet"] for a in animals)
    species = Counter(a["species"] for a in animals)
    confs = [a["confidence"] for a in animals]
    carn_species = Counter(a["species"] for a in animals if a["diet"] == "carnivore")
    carn_times = [{"species": a["species"], "track_id": a.get("track_id"),
                   "first_seen_s": a.get("first_ts")} for a in animals
                  if a["diet"] == "carnivore" and a.get("first_ts") is not None]
    summary = {
        "project_name": PROJECT_NAME,
        "analysis_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "source_name": source_name,
        "model_label": model_label,
        "total_animals": len(animals),
        "unique_species": len(species),
        "carnivores": diet["carnivore"],
        "herbivores": diet["herbivore"],
        "omnivores": diet["omnivore"],
        "unknown_diet": diet["unknown"],
        "species_counts": dict(species),
        "carnivore_species": dict(carn_species),
        "avg_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        "processing_seconds": round(float(processing_seconds), 2),
        "carnivore_timestamps": carn_times,
        "animals": animals,
    }
    if extra:
        summary.update(extra)
    return summary


def confidence_bins(animals: list[dict], bins=(0, .5, .6, .7, .8, .9, 1.0001)) -> dict:
    labels = ["<50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    counts = np.histogram([a["confidence"] for a in animals], bins=bins)[0] if animals else [0] * 6
    return dict(zip(labels, [int(c) for c in counts]))


def fmt_ts(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = float(seconds)
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"
