from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from analytics.statistics import fmt_ts
from config.settings import OUTPUT_REPORTS


def summary_rows(s: dict) -> list[tuple[str, object]]:
    rows = [("Project", s["project_name"]), ("Analysis date", s["analysis_date"]), ("Mode", s["mode"]),
            ("Source", s.get("source_name", "")), ("Model", s.get("model_label", "")),
            ("Total detected animals", s["total_animals"]), ("Unique species", s["unique_species"]),
            ("Carnivores", s["carnivores"]), ("Herbivores", s["herbivores"]), ("Omnivores", s["omnivores"]),
            ("Average confidence", f"{s['avg_confidence'] * 100:.1f}%"),
            ("Processing seconds", s.get("processing_seconds", 0))]
    for sp, n in s.get("species_counts", {}).items():
        rows.append((f"Species: {sp}", n))
    return rows


def animals_frame(s: dict) -> pd.DataFrame:
    df = pd.DataFrame(s.get("animals", []))
    if df.empty:
        return pd.DataFrame(columns=["species", "diet", "confidence", "track_id", "first_seen", "last_seen"])
    df["first_seen"] = df.get("first_ts", pd.Series(dtype=float)).map(fmt_ts)
    df["last_seen"] = df.get("last_ts", pd.Series(dtype=float)).map(fmt_ts)
    return df[["species", "diet", "confidence", "track_id", "first_seen", "last_seen"]]


def to_csv_bytes(summary: dict) -> bytes:
    buf = io.StringIO()
    pd.DataFrame(summary_rows(summary), columns=["Field", "Value"]).to_csv(buf, index=False)
    buf.write("\n")
    animals_frame(summary).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def save_csv(summary: dict, path: Path | None = None) -> Path:
    path = path or OUTPUT_REPORTS / f"report_{summary['mode'].lower().replace(' ', '_')}_{summary['analysis_date'][:19].replace(':', '').replace(' ', '_').replace('-', '')}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_csv_bytes(summary))
    return path
