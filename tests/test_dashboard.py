"""Kiểm thử giao diện khi có đủ streamlit/plotly từ requirements.txt."""

from pathlib import Path
import pytest

pytest.importorskip("plotly")
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_backtest_main_and_supplemental():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.sidebar.radio[0].set_value("Backtesting").run()
    assert not app.exception
    assert app.radio(key="backtest_scope").value == "Kiểm định chính · 2023–2025"
    assert app.selectbox(key="backtest_detail").value == "Tất cả"
    app.radio(key="backtest_scope").set_value("Giai đoạn 2026 · từ 01/01/2026").run()
    assert not app.exception
    assert any("68.27%" in item.value for item in app.markdown)
    app.selectbox(key="backtest_detail").set_value("M4").run()
    assert not app.exception
    assert any("Không phát sinh giao dịch" in element.value for element in app.info)


def test_sensitivity_all_and_no_trade():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.sidebar.radio[0].set_value("Độ nhạy").run()
    assert not app.exception
    assert app.selectbox(key="sensitivity_scope").value == "Tất cả"
    for strategy in ("M1", "M2", "M3", "M4"):
        app.selectbox(key="sensitivity_scope").set_value(strategy).run()
        assert not app.exception
    app.selectbox(key="sensitivity_metric").set_value("sharpe").run()
    assert not app.exception
    assert any("Chỉ tiêu không xác định" in element.value for element in app.info)
    app.radio(key="sensitivity_split").set_value("Phát triển · đến 2020").run()
    assert not app.exception
    assert any("12/12 cấu hình có lệnh" in element.value for element in app.markdown)
