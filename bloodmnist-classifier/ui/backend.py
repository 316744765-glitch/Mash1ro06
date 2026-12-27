"""Backend factory and the real-interface adapter.

The default is deliberately ``mock``: until A/B deliver their artefacts, the
web app must never present simulated numbers as real measurements.  Set
``BLOODCELL_BACKEND=real`` only after the real modules and runs are present.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .contract import CLASS_COUNT, HISTORY_COLUMNS
from .mock_backend import MockBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BackendUnavailableError(RuntimeError):
    """The real modules exist only after teammates merge them into the repo."""


class BackendContractError(RuntimeError):
    """A teammate module exists but does not expose the agreed v2.0 interface."""


def _workspace() -> Path:
    raw = os.environ.get("BLOODCELL_WORKDIR")
    return (Path(raw).expanduser() if raw else PROJECT_ROOT).resolve()


def _runs_dir() -> Path:
    raw = os.environ.get("BLOODCELL_RUNS_DIR")
    return (Path(raw).expanduser() if raw else _workspace() / "runs").resolve()


def _dataset_path() -> Path:
    raw = os.environ.get("BLOODCELL_DATA")
    return (
        Path(raw).expanduser()
        if raw
        else _workspace() / "data" / "bloodmnist_64.npz"
    ).resolve()


class RealBackend:
    """Adapter around the group's v2.0 ``control`` and ``predict`` modules."""

    mode = "real"
    is_mock = False
    mode_label = "真实接口"
    notice = (
        "真实模式只调用队友的 control / predict，并读取 runs/<run_id>/ 下的文件；"
        "界面不训练、不直接修改数据库。"
    )

    def __init__(self) -> None:
        self.workspace = _workspace()
        self.runs_dir = _runs_dir()
        self._control: Any = None
        self._predict: Any = None
        self.connection_error: str | None = None
        self._npz_labels: list[int] | None = None
        self._npz_data: Any = None
        if str(self.workspace) not in sys.path:
            sys.path.insert(0, str(self.workspace))
        try:
            if os.environ.get("BLOODCELL_ENGINE"):
                from . import local_engine
                control = predict = local_engine
            else:
                control = importlib.import_module("control")
                predict = importlib.import_module("predict")
            missing_control = [
                name
                for name in ("start", "send", "status", "list_runs")
                if not callable(getattr(control, name, None))
            ]
            if missing_control:
                raise BackendContractError(
                    "control.py 缺少约定函数：" + ", ".join(missing_control)
                )
            if not callable(getattr(predict, "predict_one", None)):
                raise BackendContractError("predict.py 缺少 predict_one 函数。")
            self._control = control
            self._predict = predict
        except Exception as exc:  # displayed in the UI as a setup hint
            self.connection_error = f"{type(exc).__name__}: {exc}"

    def _require_control(self) -> Any:
        if self._control is None:
            raise BackendUnavailableError(
                f"真实后端尚未就绪（工作目录 {self.workspace}）：{self.connection_error}"
            )
        return self._control

    def _require_predict(self) -> Any:
        if self._predict is None:
            raise BackendUnavailableError(
                f"真实预测接口尚未就绪（工作目录 {self.workspace}）：{self.connection_error}"
            )
        return self._predict

    # ------------------------------------------------------------------
    # Control contract: every action delegates to B's module exactly once.
    # ------------------------------------------------------------------
    def start(self, config: dict[str, Any]) -> str:
        control = self._require_control()
        # control.start() allocates its next ID from control.db.  The first B
        # handoff contained checkpoints but no database, so list_runs() is
        # empty even though run_001..003 already exist.  Starting in that
        # state would allocate run_001 again and overwrite a formal task.
        try:
            registered = control.list_runs()
        except Exception as exc:
            raise RuntimeError(
                f"control.list_runs 调用失败，已拒绝启动以保护 runs/ 中已有文件：{exc}"
            ) from exc
        if not registered and self.list_checkpoint_runs():
            raise RuntimeError(
                "control.list_runs() 为空，但 runs/ 中已有 checkpoint。"
                "control.start() 可能再次分配 run_001 并覆盖正式任务；"
                "已拒绝启动。请先补齐 B 的原始 control.db。"
            )
        try:
            return str(control.start(dict(config)))
        except Exception as exc:
            raise RuntimeError(f"control.start 调用失败：{exc}") from exc

    def send(self, run_id: str, action: str) -> None:
        control = self._require_control()
        try:
            control.send(run_id, action)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            raise RuntimeError(f"control.send 调用失败：{exc}") from exc

    def status(self, run_id: str) -> dict[str, Any]:
        control = self._require_control()
        try:
            payload = control.status(run_id)
        except Exception as exc:
            raise RuntimeError(f"control.status 调用失败：{exc}") from exc
        if not isinstance(payload, dict):
            raise BackendContractError("control.status 必须返回字典。")
        return dict(payload)

    def list_runs(self) -> list[str]:
        control = self._require_control()
        try:
            payload = control.list_runs()
        except Exception as exc:
            raise RuntimeError(f"control.list_runs 调用失败：{exc}") from exc
        return [str(item) for item in payload]

    def refresh(self) -> None:
        # Real control.status is the source of truth.  There is no local state
        # machine and no simulated timer here.
        return None

    def list_checkpoint_runs(self) -> list[str]:
        """Return run directories that have both ``config.json`` and ``best.pt``.

        This is deliberately *not* a substitute for ``control.list_runs()`` or
        ``control.status()``.  The first B handoff contained a formal M1
        checkpoint but no ``control.db``: prediction can still be exercised
        from that artefact, while the UI must say that its training status is
        unregistered.  Missing or unreadable directories are skipped.
        """
        try:
            entries = sorted(
                self.runs_dir.iterdir(), key=lambda path: path.name, reverse=True
            )
        except OSError:
            return []
        found: list[str] = []
        for path in entries:
            if not path.is_dir():
                continue
            if (path / "config.json").is_file() and (path / "best.pt").is_file():
                found.append(path.name)
        return found

    # ------------------------------------------------------------------
    # Read-only files from A and B
    # ------------------------------------------------------------------
    def _run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def get_config(self, run_id: str) -> dict[str, Any]:
        path = self._run_dir(run_id) / "config.json"
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def get_history(self, run_id: str) -> pd.DataFrame:
        path = self._run_dir(run_id) / "history.csv"
        if not path.exists():
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))

    def best_checkpoint_path(self, run_id: str) -> Path | None:
        path = self._run_dir(run_id) / "best.pt"
        return path if path.exists() else None

    def load_evaluation(self, run_id: str) -> dict[str, Any] | None:
        eval_dir = self._run_dir(run_id) / "eval"
        metrics_path = eval_dir / "metrics.json"
        if not eval_dir.is_dir() or not metrics_path.exists():
            return None
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(metrics, dict):
            return None
        return {
            "run_id": run_id,
            "metrics": metrics,
            "eval_dir": eval_dir,
            "predictions_path": eval_dir / "predictions.csv",
            "confusion_path": eval_dir / "confusion.png",
            "roc_path": eval_dir / "roc.png",
            "source": metrics.get("source", "real"),
        }

    def get_predictions(self, run_id: str) -> pd.DataFrame | None:
        path = self._run_dir(run_id) / "eval" / "predictions.csv"
        if not path.exists():
            return None
        return pd.read_csv(path)

    def all_evaluations(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        # Evaluation files are read-only evidence and can be inspected even
        # when control.db is absent (a file-level snapshot, not a DONE task).
        for run_id in dict.fromkeys([*self.list_runs(), *self.list_checkpoint_runs()]):
            evaluation = self.load_evaluation(run_id)
            if evaluation is not None:
                rows.append(evaluation)
        return rows

    # ------------------------------------------------------------------
    # Dataset-derived helpers used by the local mock-only N2 gallery.
    # They have fallbacks so the rest of the page still works if the
    # official npz is absent.
    # ------------------------------------------------------------------
    def _npz(self) -> Any:
        path = _dataset_path()
        if not path.exists():
            raise FileNotFoundError(
                f"未找到官方数据文件：{path}。请设置 BLOODCELL_DATA 或放入 "
                "data/bloodmnist_64.npz。"
            )
        if self._npz_data is None:
            self._npz_data = np.load(path, allow_pickle=False)
        return self._npz_data

    def get_test_labels(self) -> list[int]:
        if self._npz_labels is not None:
            return self._npz_labels
        try:
            data = self._npz()
            self._npz_labels = [int(x) for x in data["test_labels"].reshape(-1).tolist()]
            return self._npz_labels
        except Exception:
            return []

    def test_image(self, index: int) -> Image.Image:
        data = self._npz()
        if not hasattr(self, "_test_images"):
            self._test_images = data["test_images"]
        arr = self._test_images[index]
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    def predict_one(self, image: Image.Image, checkpoint_path: str | Path) -> dict[str, Any]:
        predict = self._require_predict()
        try:
            result = predict.predict_one(image, str(checkpoint_path))
        except Exception as exc:
            raise RuntimeError(f"predict.predict_one 调用失败：{exc}") from exc
        if not isinstance(result, dict):
            raise BackendContractError("predict.predict_one 必须返回字典。")
        needed = ("class_id", "label", "probs", "confidence")
        missing = [key for key in needed if key not in result]
        if missing:
            raise BackendContractError(
                "predict_one 返回值缺少：" + ", ".join(missing)
            )
        probs = [float(x) for x in result["probs"]]
        if len(probs) != CLASS_COUNT:
            raise BackendContractError(f"probs 长度应为 {CLASS_COUNT}，实际 {len(probs)}。")
        return {
            "class_id": int(result["class_id"]),
            "label": str(result["label"]),
            "probs": probs,
            "confidence": float(result["confidence"]),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "label": self.mode_label,
            "workspace": str(self.workspace),
            "runs_dir": str(self.runs_dir),
            "connected": self._control is not None and self._predict is not None,
            "error": self.connection_error,
            "notice": self.notice,
        }


def get_backend(mode: str | None = None) -> MockBackend | RealBackend:
    """Select mock by default; real only when explicitly requested."""
    chosen = (mode or os.environ.get("BLOODCELL_BACKEND") or "mock").strip().lower()
    if chosen in {"real", "1", "true"}:
        return RealBackend()
    if chosen not in {"mock", "simulation", "sim"}:
        raise ValueError(
            f"未知 BLOODCELL_BACKEND={chosen!r}；可选 mock（默认）或 real。"
        )
    return MockBackend()
