"""SQLite history store. Stores results only, never uploaded media."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from config.settings import DB_PATH, SCHEMA_PATH


class DatabaseManager:
    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(Path(SCHEMA_PATH).read_text(encoding="utf-8"))

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save_session(self, summary: dict) -> int:
        """Persist a summary dict (see analytics.statistics.build_summary). Returns row id."""
        uid = uuid.uuid4().hex[:12]
        now = summary.get("analysis_date") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._conn()
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO sessions (session_uid, created_at, mode, source_name, model_label, "
                    "total_animals, unique_species, carnivores, herbivores, omnivores, avg_confidence, "
                    "processing_seconds, summary_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (uid, now, summary["mode"], summary.get("source_name"), summary.get("model_label"),
                     summary["total_animals"], summary["unique_species"], summary["carnivores"],
                     summary["herbivores"], summary["omnivores"], summary["avg_confidence"],
                     summary.get("processing_seconds", 0.0), json.dumps(summary, default=str)))
                sid = cur.lastrowid
                conn.executemany(
                    "INSERT INTO detections (session_id, species, diet, confidence, track_id, first_ts, "
                    "last_ts, detected_at) VALUES (?,?,?,?,?,?,?,?)",
                    [(sid, a["species"], a["diet"], a["confidence"], a.get("track_id"),
                      a.get("first_ts"), a.get("last_ts"), now) for a in summary.get("animals", [])])
        finally:
            conn.close()
        return sid

    def list_sessions(self, limit: int | None = None) -> pd.DataFrame:
        q = ("SELECT id, session_uid, created_at, mode, source_name, total_animals, unique_species, "
             "carnivores, herbivores, omnivores, avg_confidence, processing_seconds, model_label "
             "FROM sessions ORDER BY id DESC")
        if limit:
            q += f" LIMIT {int(limit)}"
        conn = self._conn()
        try:
            return pd.read_sql_query(q, conn)
        finally:
            conn.close()

    def get_session_summary(self, session_id: int) -> dict | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT summary_json FROM sessions WHERE id=?", (session_id,)).fetchone()
        finally:
            conn.close()
        return json.loads(row["summary_json"]) if row else None

    def get_detections(self, session_id: int | None = None) -> pd.DataFrame:
        q = ("SELECT d.id, d.session_id, s.mode, d.species, d.diet, d.confidence, d.track_id, "
             "d.first_ts, d.last_ts, d.detected_at FROM detections d JOIN sessions s ON s.id=d.session_id")
        params: tuple = ()
        if session_id is not None:
            q += " WHERE d.session_id=?"
            params = (session_id,)
        conn = self._conn()
        try:
            return pd.read_sql_query(q + " ORDER BY d.id", conn, params=params)
        finally:
            conn.close()

    def totals(self) -> dict:
        df = self.get_detections()
        sessions = self.list_sessions()
        return {"sessions": len(sessions), "animals": len(df),
                "carnivore": int((df["diet"] == "carnivore").sum()),
                "herbivore": int((df["diet"] == "herbivore").sum()),
                "omnivore": int((df["diet"] == "omnivore").sum()),
                "species": int(df["species"].nunique()) if len(df) else 0}

    def delete_session(self, session_id: int) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def clear_history(self) -> None:
        conn = self._conn()
        try:
            with conn:
                conn.execute("DELETE FROM detections")
                conn.execute("DELETE FROM sessions")
        finally:
            conn.close()

    def export_csv(self) -> bytes:
        return self.get_detections().to_csv(index=False).encode("utf-8")
