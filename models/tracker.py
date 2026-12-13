"""Unique-animal bookkeeping on top of ByteTrack IDs.

ByteTrack itself runs inside Ultralytics (model.track). This class turns the
per-frame IDs into *unique animal* counts so one animal is never counted twice.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class TrackRecord:
    track_id: int
    first_ts: float
    last_ts: float
    hits: int = 0
    conf_sum: float = 0.0
    max_conf: float = 0.0
    votes: Counter = field(default_factory=Counter)   # species_key votes
    names: dict = field(default_factory=dict)          # species_key -> display name
    diets: dict = field(default_factory=dict)          # species_key -> diet

    @property
    def species_key(self) -> str:
        return self.votes.most_common(1)[0][0]

    @property
    def avg_conf(self) -> float:
        return self.conf_sum / max(self.hits, 1)


class UniqueAnimalTracker:
    def __init__(self, min_hits: int = 3):
        self.min_hits = max(1, int(min_hits))
        self.tracks: dict[int, TrackRecord] = {}
        self.visible_ids: set[int] = set()

    def update(self, detections: list, timestamp: float) -> dict:
        """Register one processed frame. Returns the set of newly confirmed track IDs."""
        newly_confirmed, visible = [], set()
        for det in detections:
            if det.track_id is None:
                continue
            tid = int(det.track_id)
            rec = self.tracks.get(tid)
            if rec is None:
                rec = self.tracks[tid] = TrackRecord(tid, timestamp, timestamp)
            was_confirmed = rec.hits >= self.min_hits
            rec.hits += 1
            rec.last_ts = timestamp
            rec.conf_sum += det.confidence
            rec.max_conf = max(rec.max_conf, det.confidence)
            rec.votes[det.species_key] += 1
            rec.names[det.species_key] = det.display_name or det.class_name
            rec.diets[det.species_key] = det.diet
            if rec.hits >= self.min_hits:
                visible.add(tid)
                if not was_confirmed:
                    newly_confirmed.append(tid)
        self.visible_ids = visible
        return {"new": newly_confirmed, "visible": visible}

    # ---- queries ----------------------------------------------------
    def confirmed(self) -> list[TrackRecord]:
        return [r for r in self.tracks.values() if r.hits >= self.min_hits]

    def diet_of(self, rec: TrackRecord) -> str:
        return rec.diets.get(rec.species_key, "unknown")

    def name_of(self, rec: TrackRecord) -> str:
        return rec.names.get(rec.species_key, rec.species_key.title())

    def unique_counts(self) -> dict:
        recs = self.confirmed()
        diet = Counter(self.diet_of(r) for r in recs)
        species = Counter(self.name_of(r) for r in recs)
        return {"total": len(recs), "carnivore": diet["carnivore"], "herbivore": diet["herbivore"],
                "omnivore": diet["omnivore"], "species": dict(species)}

    def current_visible(self) -> list[TrackRecord]:
        return [self.tracks[i] for i in self.visible_ids if i in self.tracks]

    def animal_records(self) -> list[dict]:
        """One dict per unique animal, for the database / reports."""
        out = []
        for r in sorted(self.confirmed(), key=lambda r: r.first_ts):
            out.append({"species": self.name_of(r), "species_key": r.species_key,
                        "diet": self.diet_of(r), "confidence": round(r.avg_conf, 4),
                        "max_confidence": round(r.max_conf, 4), "track_id": r.track_id,
                        "first_ts": round(r.first_ts, 2), "last_ts": round(r.last_ts, 2)})
        return out
