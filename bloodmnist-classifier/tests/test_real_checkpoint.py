"""Integration checks for the delivered formal M1 checkpoint.

These tests are about C's real adapter, not about official BloodMNIST metrics:
the final v0.4 handoff restores B's original ``runs/control.db`` (three DONE
runs), so the single-image path and the real status path can both be checked
against the formal checkpoint without a fallback to mock data.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from ui.backend import RealBackend


ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "demo" / "real_samples" / "0_嗜碱性粒细胞.png"


def test_real_m1_checkpoint_is_registered_done_from_restored_control_db() -> None:
    backend = RealBackend()
    assert backend.connection_error is None
    assert "run_001" in backend.list_checkpoint_runs()
    checkpoint = backend.best_checkpoint_path("run_001")
    assert checkpoint is not None and checkpoint.name == "best.pt"
    config = backend.get_config("run_001")
    assert config["model_id"] == "M1"
    assert config.get("data_source") == "real"

    status = backend.status("run_001")
    assert status["state"] == "DONE"
    assert status["epoch"] == 30
    assert status["step"] == status["total_steps"] == 5610


def test_real_m1_predict_one_on_a_provided_sample() -> None:
    backend = RealBackend()
    checkpoint = backend.best_checkpoint_path("run_001")
    assert checkpoint is not None
    with Image.open(SAMPLE) as image:
        result = backend.predict_one(image.convert("RGB"), checkpoint)

    assert result["class_id"] == 0
    assert result["label"] == "嗜碱性粒细胞"
    probs = result["probs"]
    assert len(probs) == 8
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    assert result["confidence"] == pytest.approx(max(probs), abs=1e-9)
    assert probs.index(max(probs)) == 0
    # Separate test JSON recorded 0.997503 for this image.  Keep a generous
    # bound so a future numeric library rebuild does not fail the UI test.
    assert result["confidence"] > 0.99


def test_real_predict_page_offers_the_formal_checkpoint(monkeypatch) -> None:
    monkeypatch.setenv("BLOODCELL_BACKEND", "real")
    app = AppTest.from_file(APP, default_timeout=90)
    app.query_params["nav"] = "predict"
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    choices = next(select for select in app.selectbox if select.label == "已保存的模型")
    assert any("run_001" in str(option) for option in choices.options)
    assert not list(app.error)
