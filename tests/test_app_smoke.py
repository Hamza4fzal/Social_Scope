"""Smoke tests: every page opens without errors (run headless with Streamlit's AppTest)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(f"app_pages/{p.name}" for p in (ROOT / "app_pages").glob("*.py"))


def open_page(page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    at.switch_page(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = open_page(page)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_prediction_trains():
    at = open_page("app_pages/prediction.py")
    at.button[0].click().run()  # "Train and evaluate"
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["last_prediction"]["honesty"]["level"] in {"ok", "weak", "none"}


def test_report_generates():
    at = open_page("app_pages/reports.py")
    at.button[0].click().run()  # "Generate report"
    assert not at.exception, [e.message for e in at.exception]
    assert any("Report ready" in s.value for s in at.success)
