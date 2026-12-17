"""Run from the root with python -m tests.smoke_app."""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py").run(timeout=45)
assert not app.exception, "Streamlit failed during startup"
