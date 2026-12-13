"""Cached resources and session state helpers."""
from __future__ import annotations

import streamlit as st

from config.settings import CUSTOM_WEIGHTS, ensure_dirs, load_user_settings
from database.db_manager import DatabaseManager
from detection.animal_classifier import SpeciesDatabase
from models.detector import AnimalDetector, ModelNotFoundError


@st.cache_resource(show_spinner="Loading detection model (first run may download the fallback baseline)...")
def _load_detector(weights_stamp: str):
    try:
        return AnimalDetector(), None
    except ModelNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # corrupted weights, incompatible versions, ...
        return None, f"The model failed to load: {exc}"


def get_detector():
    """Returns (detector | None, error_message | None). Model is loaded once and cached."""
    stamp = f"{CUSTOM_WEIGHTS.stat().st_mtime_ns if CUSTOM_WEIGHTS.exists() else 'none'}"
    return _load_detector(stamp)


def reload_detector() -> None:
    _load_detector.clear()


@st.cache_resource
def get_db() -> DatabaseManager:
    ensure_dirs()
    return DatabaseManager()


@st.cache_resource
def get_species_db() -> SpeciesDatabase:
    return SpeciesDatabase()


def get_settings() -> dict:
    if "settings" not in st.session_state:
        st.session_state["settings"] = load_user_settings()
    return st.session_state["settings"]


def record_result(summary: dict, mode: str) -> None:
    """Save to SQLite and remember as the latest analysis."""
    try:
        get_db().save_session(summary)
    except Exception as exc:
        st.warning(f"Result could not be saved to history: {exc}")
    st.session_state["last_summary"] = summary
    st.session_state["last_mode"] = mode
