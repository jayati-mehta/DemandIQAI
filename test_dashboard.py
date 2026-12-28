from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).with_name("app.py"))

def test_inventory_planner():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any(m.label == "Suggested order" for m in app.metric)
    app.number_input[0].set_value(10000).run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Suggested order") == "0 units"

def test_model_lab():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.radio[0].set_value("AI Model Lab").run()
    assert not app.exception
    assert any("Selected model:" in m.value for m in app.success)
