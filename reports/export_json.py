from __future__ import annotations

import json
from pathlib import Path

from config.settings import OUTPUT_REPORTS


def to_json_bytes(summary: dict) -> bytes:
    return json.dumps(summary, indent=2, default=str).encode("utf-8")


def save_json(summary: dict, path: Path | None = None) -> Path:
    path = path or OUTPUT_REPORTS / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_json_bytes(summary))
    return path
