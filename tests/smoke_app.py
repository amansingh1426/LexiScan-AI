"""Run from the root with python -m tests.smoke_app."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=45)
assert not app.exception, "Streamlit failed during startup"
