"""Regression checks for the UI-side mock contract.

These tests exercise the mock adapter and the Streamlit pages without PyTorch.
They do not claim to validate the real BloodMNIST model.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ui.contract import (
    CLASS_COUNT,
    CLASS_NAMES,
    HISTORY_COLUMNS,
    PREDICTION_COLUMNS,
    default_config,
    steps_per_epoch,
)
from ui.mock_backend import MockBackend
from ui.mock_seed import _binary_auc, _roc_points, compute_metrics


def _wait_for(predicate, *, timeout: float = 6.0, message: str = "条件未满足"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    pytest.fail(f"{message}（等待 {timeout:.1f} 秒后超时）")


def _wait_status(backend, run_id, condition, **kwargs):
    def check():
        snapshot = backend.status(run_id)
        return snapshot if condition(snapshot) else None

    return _wait_for(check, **kwargs)


def test_auc_direction_and_ties() -> None:
    y = np.array([1, 1, 0, 0], dtype=int)
    assert _binary_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)
    assert _binary_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(0.0)
    assert _binary_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert _binary_auc(np.array([0, 0, 0]), np.array([0.2, 0.3, 0.4])) is None

    fpr, tpr = _roc_points(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert np.array_equal(fpr, np.array([0.0, 0.0, 0.0, 1.0, 1.0])) or fpr[-1] == 1.0
    assert tpr[-1] == 1.0 and len(fpr) == len(tpr)
    assert np.all(np.diff(fpr) >= 0)
    assert np.all(np.diff(tpr) >= 0)


def test_compute_metrics_shapes_and_macro_auc() -> None:
    rng = np.random.default_rng(23)
    y_true = rng.integers(0, CLASS_COUNT, size=160)
    logits = rng.normal(size=(160, CLASS_COUNT))
    logits[np.arange(len(y_true)), y_true] += 2
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred, probs)

    assert metrics["accuracy"] == pytest.approx(float((y_true == y_pred).mean()))
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0
    assert 0.0 <= metrics["macro_auc"] <= 1.0
    assert len(metrics["per_class"]) == CLASS_COUNT
    assert sum(item["support"] for item in metrics["per_class"]) == len(y_true)
    assert [item["class_id"] for item in metrics["per_class"]] == list(range(CLASS_COUNT))
    aucs = [item["auc"] for item in metrics["per_class"]]
    assert metrics["macro_auc"] == pytest.approx(float(np.mean(aucs)))


def test_mock_lifecycle_pause_resume_stop(tmp_path: Path) -> None:
    backend = MockBackend(tmp_path / "mock")
    config = default_config("M1")
    run_id = backend.start(config)
    assert run_id.startswith("run_")
    spe = steps_per_epoch(config)

    # At least one epoch has been written before asking to pause.
    first = _wait_status(
        backend,
        run_id,
        lambda s: s["completed_epochs"] >= 1,
        message="模拟训练没有产生第一个 epoch",
    )
    assert first["state"] == "RUNNING"
    assert first["completed_epochs"] * spe <= first["step"] < (first["completed_epochs"] + 1) * spe
    assert first["total_steps"] == 30 * spe

    with pytest.raises(ValueError, match="已有任务"):
        backend.start(default_config("M2"))

    backend.send(run_id, "pause")
    in_request = backend.status(run_id)
    assert in_request["state"] in {"PAUSING", "PAUSED"}
    paused = _wait_status(
        backend,
        run_id,
        lambda s: s["state"] == "PAUSED",
        message="任务没有进入 PAUSED",
    )
    run_dir = backend.store_dir / "runs" / run_id
    assert (run_dir / "pause.pt").is_file()
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert paused["completed_epochs"] < 30
    assert paused["step"] == paused["completed_epochs"] * spe
    paused_step = paused["step"]
    time.sleep(0.65)
    after_wait = backend.status(run_id)
    assert after_wait["state"] == "PAUSED"
    assert after_wait["step"] == paused_step
    history_before = backend.get_history(run_id)
    assert list(history_before.columns) == list(HISTORY_COLUMNS)
    assert len(history_before) == paused["completed_epochs"]
    assert history_before["epoch"].is_unique

    backend.send(run_id, "resume")
    resumed = backend.status(run_id)
    assert resumed["state"] in {"RUNNING", "DONE"}
    assert resumed["run_id"] == run_id
    advanced = _wait_status(
        backend,
        run_id,
        lambda s: s["completed_epochs"] > paused["completed_epochs"],
        message="恢复后没有进入下一批/下一轮",
    )
    assert advanced["completed_epochs"] > paused["completed_epochs"]
    history_resumed = backend.get_history(run_id)
    assert history_resumed["epoch"].is_monotonic_increasing
    assert history_resumed["epoch"].is_unique

    backend.send(run_id, "stop")
    stopped = _wait_status(
        backend,
        run_id,
        lambda s: s["state"] == "STOPPED",
        message="任务没有进入 STOPPED",
    )
    stopped_step = stopped["step"]
    time.sleep(0.55)
    assert backend.status(run_id)["step"] == stopped_step
    assert backend.status(run_id)["state"] == "STOPPED"
    with pytest.raises(ValueError):
        backend.send(run_id, "resume")
    with pytest.raises(ValueError):
        backend.send(run_id, "bogus")

    # STOPPED is terminal, so a new training may start.
    new_id = backend.start(default_config("M1"))
    assert new_id != run_id


def test_finished_mock_run_writes_eval_files(tmp_path: Path) -> None:
    backend = MockBackend(tmp_path / "mock")
    config = default_config("M2")
    config["epochs"] = 1
    config["batch_size"] = 32
    run_id = backend.start(config)
    done = _wait_status(
        backend,
        run_id,
        lambda s: s["state"] == "DONE",
        timeout=4.0,
        message="单轮模拟训练未完成",
    )
    run_dir = backend.store_dir / "runs" / run_id
    for name in (
        "config.json",
        "history.csv",
        "latest.pt",
        "best.pt",
        "eval/predictions.csv",
        "eval/metrics.json",
        "eval/confusion.png",
        "eval/roc.png",
    ):
        path = run_dir / name
        assert path.is_file() and path.stat().st_size > 0, name
    # The task book lists exactly four eval artifacts; do not leave helper
    # metadata inside the deliverable eval/ directory.
    assert {p.name for p in (run_dir / "eval").iterdir()} == {
        "predictions.csv", "metrics.json", "confusion.png", "roc.png"
    }
    assert done["completed_epochs"] == 1
    history = backend.get_history(run_id)
    assert len(history) == 1
    assert list(history.columns) == list(HISTORY_COLUMNS)

    predictions = backend.get_predictions(run_id)
    assert predictions is not None
    assert list(predictions.columns) == list(PREDICTION_COLUMNS)
    assert len(predictions) == 3421
    assert predictions["index"].tolist() == list(range(3421))
    probability_columns = [f"p{i}" for i in range(CLASS_COUNT)]
    probs = predictions[probability_columns].to_numpy(dtype=float)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(probs.argmax(axis=1), predictions["y_pred"].to_numpy())

    evaluation = backend.load_evaluation(run_id)
    assert evaluation is not None
    metrics = evaluation["metrics"]
    assert metrics["accuracy"] == pytest.approx(
        float((predictions["y_true"] == predictions["y_pred"]).mean())
    )
    assert 0.0 <= metrics["macro_auc"] <= 1.0
    assert metrics["macro_auc"] > 0.5  # regression for the old inverted AUC
    assert metrics["macro_auc"] == pytest.approx(
        float(np.mean([row["auc"] for row in metrics["per_class"]]))
    )
    for name in ("confusion.png", "roc.png"):
        with Image.open(run_dir / "eval" / name) as image:
            image.verify()


def test_predict_one_contract_and_eval_consistency(tmp_path: Path) -> None:
    backend = MockBackend(tmp_path / "mock")
    checkpoint = backend.best_checkpoint_path("demo_M1")
    assert checkpoint is not None
    image = backend.test_image(1008)
    result = backend.predict_one(image, checkpoint)
    probs = np.asarray(result["probs"], dtype=float)
    assert len(probs) == CLASS_COUNT
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert int(probs.argmax()) == result["class_id"]
    assert result["confidence"] == pytest.approx(float(probs.max()))
    assert result["label"] == CLASS_NAMES[result["class_id"]]

    predictions = backend.get_predictions("demo_M1")
    row = predictions.loc[predictions["index"] == 1008].iloc[0]
    expected = np.asarray([row[f"p{i}"] for i in range(CLASS_COUNT)], dtype=float)
    assert result["class_id"] == int(row["y_pred"])
    assert np.max(np.abs(probs - expected)) <= 1e-9

    # Unknown pictures still receive a valid deterministic mock response.
    unknown = Image.new("RGB", (64, 64), color=(120, 40, 90))
    first = backend.predict_one(unknown, checkpoint)
    second = backend.predict_one(unknown, checkpoint)
    assert first == second
    assert np.asarray(first["probs"]).sum() == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(FileNotFoundError):
        backend.predict_one(image, tmp_path / "missing.pt")


def test_sample_manifest_points_at_real_images() -> None:
    root = Path(__file__).resolve().parents[1]
    samples = root / "demo" / "samples"
    manifest = pd.read_csv(samples / "manifest.csv")
    assert len(manifest) >= 8
    for name in manifest["file"]:
        path = samples / name
        assert path.is_file()
        with Image.open(path) as image:
            assert image.size == (64, 64)
