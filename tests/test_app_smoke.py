"""Starts the real Streamlit app headlessly and opens every page."""
import pytest
from streamlit.testing.v1 import AppTest

ROOT = __file__.rsplit("tests", 1)[0]
PAGES = ["Dashboard", "Image Detection", "Video Detection", "Live Camera", "Species Explorer",
         "Analytics & Reports", "Detection History", "Model Information", "Settings"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(ROOT + "app.py", default_timeout=120).run()
    assert not at.exception, at.exception
    radio = at.radio(key="nav")
    label = next(o for o in radio.options if page in o)
    at.radio(key="nav").set_value(label).run()
    assert not at.exception, f"{page}: {at.exception}"
