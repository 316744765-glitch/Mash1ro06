"""Streamlit AppTest flows: navigation, query state, and the four buttons."""

from __future__ import annotations

import json
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from ui.mock_backend import MockBackend


APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _run_param(app):
    # Streamlit AppTest 在不同版本中返回字符串或单元素列表。
    value = app.query_params["run"]
    if isinstance(value, list):
        assert len(value) == 1
        return value[0]
    return value


def _make_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=40)
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def _wait(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_three_pages_render_and_compare_metrics(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLOODCELL_BACKEND", "mock")
    monkeypatch.setenv("BLOODCELL_MOCK_STORE", str(tmp_path / "mock"))
    app = _make_app()
    assert app.radio[0].value == "训练控制"
    assert app.button(key="start_training").disabled is False

    app.query_params["nav"] = "predict"
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert app.radio[0].value == "单图识别"
    assert any(select.label == "已保存的模型" for select in app.selectbox)

    app.query_params["nav"] = "compare"
    app.query_params["run"] = "demo_M1"
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert app.radio[0].value == "实验对比"
    metrics = json.loads(
        (tmp_path / "mock" / "runs" / "demo_M1" / "eval" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    shown = {metric.label: metric.value for metric in app.metric}
    assert shown["Accuracy · 准确率"] == f"{metrics['accuracy'] * 100:.2f}%"
    assert shown["Macro-F1"] == f"{metrics['macro_f1'] * 100:.2f}%"
    assert shown["Weighted-F1"] == f"{metrics['weighted_f1'] * 100:.2f}%"
    # Regression: the old _binary_auc direction showed ~2% instead of ~96%.
    assert shown["Macro-AUC"] == f"{metrics['macro_auc'] * 100:.2f}%"
    assert metrics["macro_auc"] > 0.5
    assert len(app.dataframe) >= 5


def test_controls_pause_resume_stop_and_refresh_does_not_restart(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BLOODCELL_BACKEND", "mock")
    monkeypatch.setenv("BLOODCELL_MOCK_STORE", str(tmp_path / "mock"))
    app = _make_app()
    app.button(key="start_training").click().run()
    assert not app.exception, [e.message for e in app.exception]
    run_id = _run_param(app)
    backend = MockBackend(tmp_path / "mock")
    assert backend.status(run_id)["state"] in {"RUNNING"}
    assert [p.name for p in (tmp_path / "mock" / "runs").glob("run_*")] == [run_id]

    # Re-running the page and selecting the same query param must not start a
    # second training or create another run id.
    app.run()
    app.run()
    assert _run_param(app) == run_id
    assert [p.name for p in (tmp_path / "mock" / "runs").glob("run_*")] == [run_id]
    assert app.button(key="start_training").disabled is True

    pause_button = app.button(key=f"pause_{run_id}")
    assert pause_button.disabled is False
    pause_button.click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert _wait(lambda: backend.status(run_id)["state"] == "PAUSED")
    paused = backend.status(run_id)
    assert paused["completed_epochs"] < 30
    assert (tmp_path / "mock" / "runs" / run_id / "pause.pt").is_file()

    app.run()
    assert app.button(key=f"pause_{run_id}").disabled is True
    assert app.button(key=f"resume_{run_id}").disabled is False
    assert app.button(key=f"stop_{run_id}").disabled is False
    app.button(key=f"resume_{run_id}").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert backend.status(run_id)["state"] == "RUNNING"
    assert _wait(
        lambda: backend.status(run_id)["completed_epochs"] > paused["completed_epochs"]
    )

    app.run()
    stop_button = app.button(key=f"stop_{run_id}")
    assert stop_button.disabled is False
    stop_button.click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert _wait(lambda: backend.status(run_id)["state"] == "STOPPED")
    stopped_step = backend.status(run_id)["step"]
    time.sleep(0.45)
    assert backend.status(run_id)["step"] == stopped_step

    app.run()
    assert app.button(key="start_training").disabled is False
    assert app.button(key=f"resume_{run_id}").disabled is True
    # A page refresh/reopen restores the run picker but does not call start().
    reopened = AppTest.from_file(APP, default_timeout=40)
    reopened.query_params["nav"] = "train"
    reopened.query_params["run"] = run_id
    reopened.run()
    assert not reopened.exception, [e.message for e in reopened.exception]
    assert [p.name for p in (tmp_path / "mock" / "runs").glob("run_*")] == [run_id]
    assert backend.status(run_id)["state"] == "STOPPED"
