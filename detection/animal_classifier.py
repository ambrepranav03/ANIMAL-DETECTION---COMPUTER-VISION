"""Species -> dietary category mapping (separate from the detector)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from config.settings import SPECIES_DB_PATH

DIETS = ("carnivore", "herbivore", "omnivore")


def normalize(name: str) -> str:
    name = re.sub(r"\(.*?\)", "", str(name).lower())
    name = re.sub(r"[_\-]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


class SpeciesDatabase:
    """Loads config/species_database.json and resolves model class names."""

    def __init__(self, path: Path | str = SPECIES_DB_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.species: list[dict] = data["species"]
        self._index: dict[str, dict] = {}
        for entry in self.species:
            self._index[normalize(entry["key"])] = entry
            self._index[normalize(entry["common_name"])] = entry
            for alias in entry.get("aliases", []):
                self._index.setdefault(normalize(alias), entry)

    def lookup(self, class_name: str) -> dict | None:
        return self._index.get(normalize(class_name))

    def diet_of(self, class_name: str) -> str:
        entry = self.lookup(class_name)
        return entry["diet"] if entry else "unknown"

    def display_name(self, class_name: str) -> str:
        entry = self.lookup(class_name)
        return entry["common_name"] if entry else str(class_name).title()

    def enrich(self, detections: list) -> list:
        """Attach diet / display name to Detection objects in place."""
        for det in detections:
            entry = self.lookup(det.class_name)
            det.diet = entry["diet"] if entry else "unknown"
            det.species_key = entry["key"] if entry else normalize(det.class_name)
            det.display_name = entry["common_name"] if entry else str(det.class_name).title()
        return detections

    def supported_keys(self, model_class_names) -> set[str]:
        """Species keys the loaded model can truly recognise."""
        keys = set()
        for name in model_class_names:
            entry = self.lookup(name)
            if entry:
                keys.add(entry["key"])
        return keys

    def unmapped_classes(self, model_class_names) -> list[str]:
        return [n for n in model_class_names if self.lookup(n) is None]

    def by_diet(self, diet: str) -> list[dict]:
        return [s for s in self.species if s["diet"] == diet]
