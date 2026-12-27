"""Real-data acceptance checks for the final B/A handoff (v0.4).

These tests cover C's read-only real integration: the three formal checkpoints,
the M2 acceptance kit, A's formal eval/history files, the restored original
control database (three DONE runs), and the defensive guard that still
prevents an empty database from re-allocating ``run_001``.

They never call the real ``control.start`` and never modify ``runs/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ui.backend import RealBackend


ROOT = Path(__file__).resolve().parents[1]
ACCEPTANCE = ROOT / "demo" / "acceptance_M2"
SAMPLE = ACCEPTANCE / "val_M2.png"
REF = ACCEPTANCE / "ref.json"


def test_m2_acceptance_sample_matches_b_reference() -> None:
    backend = RealBackend()
    checkpoint = backend.best_checkpoint_path("run_002")
    assert checkpoint is not None
    assert backend.get_config("run_002")["model_id"] == "M2"
    reference = json.loads(REF.read_text(encoding="utf-8"))
    with Image.open(SAMPLE) as image:
        result = backend.predict_one(image.convert("RGB"), checkpoint)

    assert reference["index"] == 693
    assert result["class_id"] == reference["prediction"]["class_id"] == 6
    assert result["label"] == reference["prediction"]["label"] == "中性粒细胞"
    # CPU reduction order may change final digits across thread counts.
    assert result["confidence"] == pytest.approx(
        reference["prediction"]["confidence"], rel=0.0, abs=1e-5
    )
    assert np.allclose(
        result["probs"], reference["prediction"]["probs"], rtol=0.0, atol=1e-6
    )
    assert sum(result["probs"]) == pytest.approx(1.0, abs=1e-6)
    assert max(result["probs"]) == pytest.approx(result["confidence"], abs=1e-9)
    assert all(float(delta) <= 1e-5 for _, _, delta in reference["checks"])


def test_all_three_formal_checkpoints_run_on_the_same_acceptance_image() -> None:
    backend = RealBackend()
    with Image.open(SAMPLE) as image:
        rgb = image.convert("RGB")
        for run_id, model_id in (
            ("run_001", "M1"),
            ("run_002", "M2"),
            ("run_003", "M3"),
        ):
            checkpoint = backend.best_checkpoint_path(run_id)
            assert checkpoint is not None
            assert backend.get_config(run_id)["model_id"] == model_id
            result = backend.predict_one(rgb, checkpoint)
            assert result["class_id"] == 6
            assert result["label"] == "中性粒细胞"
            assert len(result["probs"]) == 8
            assert result["confidence"] == pytest.approx(max(result["probs"]), abs=1e-9)
            assert sum(result["probs"]) == pytest.approx(1.0, abs=1e-6)


def test_formal_eval_history_and_checkpoints_are_visible_as_file_snapshots() -> None:
    backend = RealBackend()
    assert {"run_001", "run_002", "run_003"}.issubset(backend.list_checkpoint_runs())
    evaluations = {item["run_id"]: item for item in backend.all_evaluations()}
    assert {"run_001", "run_002", "run_003"}.issubset(evaluations)

    expected = {
        "run_001": (0.9675533469745689, 0.9655234242035758, 0.9982760363448409, 9),
        "run_002": (0.9701841566793336, 0.9691245684050552, 0.9988482802015033, 24),
        "run_003": (0.9733995907629348, 0.970356161937193, 0.999052973194587, 18),
    }
    for run_id, (accuracy, macro_f1, macro_auc, best_epoch) in expected.items():
        evaluation = evaluations[run_id]
        metrics = evaluation["metrics"]
        assert evaluation["source"] == "real"
        assert metrics["accuracy"] == pytest.approx(accuracy, abs=1e-12)
        assert metrics["macro_f1"] == pytest.approx(macro_f1, abs=1e-12)
        assert metrics["macro_auc"] == pytest.approx(macro_auc, abs=1e-12)
        assert len(metrics["per_class"]) == 8
        for name in ("predictions.csv", "metrics.json", "confusion.png", "roc.png"):
            assert (ROOT / "runs" / run_id / "eval" / name).is_file()
        predictions = backend.get_predictions(run_id)
        assert predictions is not None and len(predictions) == 3421
        history = backend.get_history(run_id)
        assert len(history) == 30
        assert {"epoch", "val_loss", "val_macro_f1", "seconds"}.issubset(history.columns)
        assert int(history.loc[history["val_loss"].idxmin(), "epoch"]) == best_epoch
        assert history["seconds"].sum() > 1300


def test_restored_control_db_is_the_source_of_truth_for_three_done_runs() -> None:
    backend = RealBackend()
    assert backend.connection_error is None
    # 用户可以在网页里继续新建 run_004、run_005……，它们不应让本测试失效。
    # 这里只核验随交付包提供的三组正式实验仍然完整、状态没有串。
    assert {"run_001", "run_002", "run_003"}.issubset(backend.list_runs())
    for run_id in ("run_001", "run_002", "run_003"):
        status = backend.status(run_id)
        assert status["state"] == "DONE"
        assert status["epoch"] == 30
        assert status["step"] == status["total_steps"] == 5610
        assert backend.best_checkpoint_path(run_id) is not None
        assert backend.load_evaluation(run_id) is not None


def test_backend_delegates_start_when_the_original_database_is_present(monkeypatch) -> None:
    backend = RealBackend()
    calls: list[dict] = []
    config = {
        "model_id": "M1",
        "lr": 0.001,
        "optimizer": "Adam",
        "activation": "ReLU",
        "batch_size": 64,
        "epochs": 30,
        "seed": 42,
    }

    def fake_start(payload: dict) -> str:
        calls.append(dict(payload))
        return "run_999"

    monkeypatch.setattr(backend._control, "start", fake_start)
    assert backend.start(config) == "run_999"
    assert calls == [config]


def test_start_guard_protects_formal_runs_when_control_has_no_rows(monkeypatch) -> None:
    backend = RealBackend()
    assert backend._control is not None
    # Even if B later chooses to clear the SQLite DB, the presence of formal
    # checkpoints must win: an empty control.list_runs() would make
    # control.start() allocate run_001 again and overwrite formal artefacts.
    monkeypatch.setattr(backend._control, "list_runs", lambda: [])
    before = sorted(path.name for path in (ROOT / "runs").iterdir())
    with pytest.raises(RuntimeError, match="可能再次分配 run_001"):
        backend.start({"model_id": "M1"})
    assert sorted(path.name for path in (ROOT / "runs").iterdir()) == before
