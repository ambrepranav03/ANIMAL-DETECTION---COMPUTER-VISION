CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_uid TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    source_name TEXT,
    model_label TEXT,
    total_animals INTEGER DEFAULT 0,
    unique_species INTEGER DEFAULT 0,
    carnivores INTEGER DEFAULT 0,
    herbivores INTEGER DEFAULT 0,
    omnivores INTEGER DEFAULT 0,
    avg_confidence REAL DEFAULT 0,
    processing_seconds REAL DEFAULT 0,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    species TEXT,
    diet TEXT,
    confidence REAL,
    track_id INTEGER,
    first_ts REAL,
    last_ts REAL,
    detected_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_session ON detections(session_id);
