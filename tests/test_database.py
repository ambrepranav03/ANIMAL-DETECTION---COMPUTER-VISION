import pytest

from analytics.statistics import build_summary
from database.db_manager import DatabaseManager


def _summary(mode="Image"):
    animals = [
        {"species": "Lion", "diet": "carnivore", "confidence": 0.9, "track_id": 1, "first_ts": 1.0, "last_ts": 5.0},
        {"species": "Deer", "diet": "herbivore", "confidence": 0.8, "track_id": 2, "first_ts": 2.0, "last_ts": 6.0},
        {"species": "Boar", "diet": "omnivore", "confidence": 0.7, "track_id": 3, "first_ts": None, "last_ts": None},
    ]
    return build_summary(mode, "x.mp4", animals, "test-model", 1.5)


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "t.db")


def test_save_and_read_back(db):
    sid = db.save_session(_summary())
    sessions = db.list_sessions()
    assert len(sessions) == 1 and sessions.iloc[0]["carnivores"] == 1
    assert db.get_session_summary(sid)["species_counts"] == {"Lion": 1, "Deer": 1, "Boar": 1}
    det = db.get_detections(sid)
    assert len(det) == 3 and set(det["diet"]) == {"carnivore", "herbivore", "omnivore"}


def test_totals_and_export(db):
    db.save_session(_summary("Image"))
    db.save_session(_summary("Video"))
    t = db.totals()
    assert t["animals"] == 6 and t["carnivore"] == 2 and t["sessions"] == 2
    assert b"species" in db.export_csv()


def test_delete_and_clear(db):
    a = db.save_session(_summary())
    db.save_session(_summary())
    db.delete_session(a)
    assert len(db.list_sessions()) == 1 and len(db.get_detections()) == 3   # cascade
    db.clear_history()
    assert db.list_sessions().empty and db.get_detections().empty


def test_empty_totals(db):
    assert db.totals()["animals"] == 0
