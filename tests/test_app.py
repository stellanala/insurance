import pytest
from streamlit.testing.v1 import AppTest


def open_page(name):
    at = AppTest.from_file("../src/app.py", default_timeout=90).run()
    return at.switch_page(f"views/{name}.py").run()


@pytest.mark.parametrize("name", ["dashboard", "exploration", "prediction", "performance", "about"])
def test_page_renders(name):
    assert not open_page(name).exception


@pytest.mark.parametrize("model", ["Random Forest", "MLP"])
def test_predict_button(model):
    at = open_page("prediction")
    at.radio[0].set_value(model).run()
    assert not at.metric  # belum ada hasil sebelum tombol ditekan
    next(b for b in at.button if b.label == "Predict Risk").click().run()
    assert not at.exception and not at.error and len(at.metric) == 1
