"""A stateful, file-backed simulation of B's control and prediction contract.

The mock keeps its own data in ``mock_store/`` so that it can never be mistaken
for a real training run.  It has no PyTorch dependency: elapsed wall-clock time
advances a deterministic set of simulated epochs and checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from .contract import (
    ACTIVE_STATES,
    CLASS_COUNT,
    CLASS_NAMES,
    HISTORY_COLUMNS,
    MODEL_INFO,
    PREDICTION_COLUMNS,
    SPLIT_SIZES,
    STATE_LABELS,
    config_document,
    generate_history,
    steps_per_epoch,
    validate_run_config,
)
from .mock_seed import (
    MOCK_NOTICE,
    _checkpoint_placeholder,
    ensure_mock_store,
    read_json,
    utc_now,
    write_eval_files,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOCK_STORE = PROJECT_ROOT / "mock_store"


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Best-effort inter-process lock; Streamlit can refresh more than once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            # Lock a single byte covering the empty file as well.
            for _ in range(2):
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.03)
            try:
                yield
            finally:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _epoch_duration(plan: list[dict[str, Any]], idx: int) -> float:
    return max(0.05, float(plan[idx]["seconds"]))


class MockBackend:
    """In-memory state machine persisted to files, for UI-only development."""

    mode = "mock"
    is_mock = True
    mode_label = "模拟适配器（非真实训练）"
    notice = MOCK_NOTICE

    def __init__(self, store_dir: str | Path | None = None) -> None:
        raw = store_dir or os.environ.get("BLOODCELL_MOCK_STORE") or DEFAULT_MOCK_STORE
        self.store_dir = Path(raw).resolve()
        ensure_mock_store(self.store_dir)
        self.control_path = self.store_dir / "mock_control.json"
        self.lock_path = self.store_dir / ".mock.lock"

    # ------------------------------------------------------------------
    # Registry and timing
    # ------------------------------------------------------------------
    @property
    def runs_dir(self) -> Path:
        return self.store_dir / "runs"

    def _read_registry(self) -> dict[str, Any]:
        data = read_json(self.control_path)
        if not isinstance(data, dict) or not isinstance(data.get("runs"), dict):
            raise RuntimeError("模拟数据存储损坏：找不到 mock_control.json。")
        return data

    def _save_registry(self, registry: dict[str, Any]) -> None:
        write_json(self.control_path, registry)

    def _run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def _read_plan(self, run_id: str) -> list[dict[str, Any]]:
        data = read_json(self._run_dir(run_id) / "mock_history_plan.json", [])
        if not isinstance(data, list):
            return []
        return data

    def _read_run_config(self, run_id: str) -> dict[str, Any]:
        data = read_json(self._run_dir(run_id) / "config.json", {})
        return data if isinstance(data, dict) else {}

    def _write_history(self, run_id: str, plan: list[dict[str, Any]], count: int) -> None:
        frame = pd.DataFrame(plan[:count], columns=list(HISTORY_COLUMNS))
        path = self._run_dir(run_id) / "history.csv"
        temp = path.with_suffix(".csv.tmp")
        frame.to_csv(temp, index=False)
        temp.replace(path)

    def _record_epoch(self, entry: dict[str, Any], plan: list[dict[str, Any]]) -> None:
        run_id = entry["run_id"]
        completed = int(entry.get("completed_epochs", 0)) + 1
        completed = min(completed, len(plan))
        self._write_history(run_id, plan, completed)
        entry["completed_epochs"] = completed
        entry["epoch"] = completed
        cfg = self._read_run_config(run_id)
        spe = steps_per_epoch(cfg)
        entry["step"] = completed * spe
        entry["total_steps"] = len(plan) * spe
        row = plan[completed - 1]
        old_best = entry.get("best_val_loss")
        if old_best is None or float(row["val_loss"]) < float(old_best):
            entry["best_epoch"] = completed
            entry["best_val_loss"] = float(row["val_loss"])
            _checkpoint_placeholder(self._run_dir(run_id) / "best.pt", run_id, cfg, row)
        _checkpoint_placeholder(self._run_dir(run_id) / "latest.pt", run_id, cfg, row)
        entry["updated_at"] = utc_now()

    def _finish_done(self, entry: dict[str, Any], plan: list[dict[str, Any]]) -> None:
        run_id = entry["run_id"]
        cfg = self._read_run_config(run_id)
        write_eval_files(self.store_dir, run_id, cfg, plan)
        entry["state"] = "DONE"
        entry["epoch"] = len(plan)
        entry["completed_epochs"] = len(plan)
        entry["step"] = int(entry.get("total_steps", 0))
        entry["finished_at"] = utc_now()
        entry["message"] = "模拟演示任务已完成；本次结果不是 BloodMNIST 实测。"
        entry["pause_requested"] = False
        entry["stop_requested"] = False

    def _advance_entry(self, entry: dict[str, Any], plan: list[dict[str, Any]], now: float) -> bool:
        """Advance a single registry entry in-place. Returns changed flag."""
        state = entry.get("state")
        if state not in ACTIVE_STATES or not plan:
            return False
        run_id = entry["run_id"]
        cfg = self._read_run_config(run_id)
        spe = steps_per_epoch(cfg)
        total = len(plan)
        changed = False
        last_tick = float(entry.get("last_tick_at") or now)
        entry["last_tick_at"] = last_tick

        while (
            entry.get("state") == "RUNNING"
            and int(entry.get("completed_epochs", 0)) < total
            and now >= last_tick + _epoch_duration(plan, int(entry["completed_epochs"]))
        ):
            idx = int(entry["completed_epochs"])
            last_tick += _epoch_duration(plan, idx)
            self._record_epoch(entry, plan)
            changed = True
            entry["last_tick_at"] = last_tick
            if int(entry["completed_epochs"]) >= total:
                self._finish_done(entry, plan)
                return True

        state = entry.get("state")
        if state == "RUNNING":
            idx = int(entry["completed_epochs"])
            if idx < total:
                elapsed = max(0.0, now - last_tick)
                fraction = min(0.9999, elapsed / _epoch_duration(plan, idx))
                new_step = min(
                    int(entry["total_steps"]),
                    int(idx * spe + fraction * spe),
                )
                if new_step != int(entry.get("step", 0)):
                    entry["step"] = new_step
                    changed = True
                new_epoch = idx + 1
                if new_epoch != int(entry.get("epoch", 0)):
                    entry["epoch"] = new_epoch
                    changed = True
            return changed

        if state in {"PAUSING", "STOPPING"}:
            idx = int(entry["completed_epochs"])
            if idx < total and now >= last_tick + _epoch_duration(plan, idx):
                self._record_epoch(entry, plan)
                entry["last_tick_at"] = last_tick + _epoch_duration(plan, idx)
                changed = True
                if int(entry["completed_epochs"]) >= total:
                    self._finish_done(entry, plan)
                    return True
                if state == "PAUSING":
                    # 与真实控制器的约定一致：本轮更新结束后先写完整断点，
                    # 成功后才把状态从 PAUSING 切到 PAUSED。
                    completed = int(entry["completed_epochs"])
                    _checkpoint_placeholder(
                        self._run_dir(run_id) / "pause.pt",
                        run_id,
                        cfg,
                        plan[max(0, completed - 1)],
                    )
                    entry["state"] = "PAUSED"
                    entry["pause_requested"] = False
                    entry["message"] = (
                        "已在本轮结束后自动保存 pause.pt，步数已冻结；可继续或停止。"
                    )
                    entry["step"] = int(entry["completed_epochs"]) * spe
                    entry["epoch"] = int(entry["completed_epochs"])
                else:
                    entry["state"] = "STOPPED"
                    entry["stop_requested"] = False
                    entry["finished_at"] = utc_now()
                    entry["message"] = (
                        "已在本轮结束后停止，保留已有日志和可用权重；本任务不能再继续。"
                    )
                    entry["step"] = int(entry["completed_epochs"]) * spe
                    entry["epoch"] = int(entry["completed_epochs"])
            else:
                elapsed = max(0.0, now - last_tick)
                fraction = min(0.9999, elapsed / _epoch_duration(plan, idx))
                new_step = min(
                    int(entry["total_steps"]),
                    int(idx * spe + fraction * spe),
                )
                if new_step != int(entry.get("step", 0)):
                    entry["step"] = new_step
                    changed = True
            return changed

        return changed

    def _refresh_locked(self, registry: dict[str, Any], now: float | None = None) -> bool:
        now = time.time() if now is None else now
        changed = False
        for entry in registry["runs"].values():
            plan = self._read_plan(entry["run_id"])
            changed = self._advance_entry(entry, plan, now) or changed
        return changed

    def refresh(self) -> None:
        """Advance elapsed simulated training; call roughly once per second."""
        with _file_lock(self.lock_path):
            registry = self._read_registry()
            if self._refresh_locked(registry):
                self._save_registry(registry)

    # ------------------------------------------------------------------
    # Training control contract
    # ------------------------------------------------------------------
    def start(self, config: dict[str, Any]) -> str:
        cfg = validate_run_config(config)
        with _file_lock(self.lock_path):
            registry = self._read_registry()
            self._refresh_locked(registry)
            active = [
                rid
                for rid, entry in registry["runs"].items()
                if entry.get("state") in ACTIVE_STATES
            ]
            if active:
                raise ValueError(
                    "已有任务在运行或暂停，不能再开新训练。请先继续并结束/停止当前任务。"
                )
            number = int(registry.get("next_run_number", 1))
            while f"run_{number:03d}" in registry["runs"]:
                number += 1
            run_id = f"run_{number:03d}"
            registry["next_run_number"] = number + 1
            now = time.time()
            plan = generate_history(cfg, nonce=run_id)
            run_dir = self._run_dir(run_id)
            run_dir.mkdir(parents=True, exist_ok=False)
            doc = config_document(cfg)
            doc["run_id"] = run_id
            doc["source"] = "mock"
            doc["created_at"] = utc_now()
            write_json(run_dir / "config.json", doc)
            write_json(run_dir / "mock_history_plan.json", plan)
            self._write_history(run_id, plan, 0)
            spe = steps_per_epoch(doc)
            registry["runs"][run_id] = {
                "run_id": run_id,
                "state": "RUNNING",
                "completed_epochs": 0,
                "epoch": 1,
                "step": 0,
                "total_steps": int(cfg["epochs"]) * spe,
                "total_epochs": int(cfg["epochs"]),
                "message": "模拟训练进行中（不执行 PyTorch，也不读取 BloodMNIST）。",
                "created_at": doc["created_at"],
                "started_at": doc["created_at"],
                "finished_at": None,
                "last_tick_at": now,
                "transition_started": now,
                "pause_requested": False,
                "stop_requested": False,
                "is_demo": False,
                "source": "mock",
                "best_epoch": None,
                "best_val_loss": None,
            }
            self._save_registry(registry)
            return run_id

    def send(self, run_id: str, action: str) -> None:
        if action not in {"pause", "resume", "stop"}:
            raise ValueError(f"无效操作：{action}；只允许 pause、resume、stop。")
        with _file_lock(self.lock_path):
            registry = self._read_registry()
            self._refresh_locked(registry)
            entry = registry["runs"].get(run_id)
            if entry is None:
                raise ValueError(f"找不到任务：{run_id}")
            state = entry.get("state", "IDLE")
            if action == "pause":
                if state != "RUNNING":
                    raise ValueError(
                        f"当前状态为 {STATE_LABELS.get(state, state)}，只有 RUNNING 可以暂停。"
                    )
                entry["state"] = "PAUSING"
                entry["pause_requested"] = True
                entry["transition_started"] = time.time()
                entry["message"] = "已收到暂停请求，等待本轮更新结束并写入 pause.pt。"
            elif action == "resume":
                if state != "PAUSED":
                    raise ValueError(
                        f"当前状态为 {STATE_LABELS.get(state, state)}，只有 PAUSED 可以继续。"
                    )
                entry["state"] = "RUNNING"
                entry["pause_requested"] = False
                entry["last_tick_at"] = time.time()
                entry["message"] = "已从暂停断点继续，沿用原 run_id 和原配置。"
            elif action == "stop":
                if state == "RUNNING":
                    entry["state"] = "STOPPING"
                    entry["stop_requested"] = True
                    entry["transition_started"] = time.time()
                    entry["message"] = "已收到停止请求，等待本轮更新结束后归档并退出。"
                elif state == "PAUSED":
                    entry["state"] = "STOPPED"
                    entry["stop_requested"] = False
                    entry["finished_at"] = utc_now()
                    entry["message"] = "已停止，保留已有日志和可用权重；本任务不能再继续。"
                else:
                    raise ValueError(
                        f"当前状态为 {STATE_LABELS.get(state, state)}，该状态不能停止。"
                    )
            self._save_registry(registry)

    def status(self, run_id: str) -> dict[str, Any]:
        with _file_lock(self.lock_path):
            registry = self._read_registry()
            if self._refresh_locked(registry):
                self._save_registry(registry)
            entry = registry["runs"].get(run_id)
            if entry is None:
                raise ValueError(f"找不到任务：{run_id}")
            return dict(entry)

    def list_runs(self) -> list[str]:
        with _file_lock(self.lock_path):
            registry = self._read_registry()
            if self._refresh_locked(registry):
                self._save_registry(registry)
            # Newest-created first.  dict preserves insertion and new runs append.
            return list(reversed(list(registry["runs"].keys())))

    # ------------------------------------------------------------------
    # Files exposed to the UI
    # ------------------------------------------------------------------
    def get_config(self, run_id: str) -> dict[str, Any]:
        cfg = self._read_run_config(run_id)
        if not cfg:
            raise FileNotFoundError(f"找不到 {run_id} 的 config.json。")
        return cfg

    def get_history(self, run_id: str) -> pd.DataFrame:
        self.refresh()
        path = self._run_dir(run_id) / "history.csv"
        if not path.exists():
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
        return frame

    def best_checkpoint_path(self, run_id: str) -> Path | None:
        path = self._run_dir(run_id) / "best.pt"
        return path if path.exists() else None

    def load_evaluation(self, run_id: str) -> dict[str, Any] | None:
        self.refresh()
        eval_dir = self._run_dir(run_id) / "eval"
        metrics_path = eval_dir / "metrics.json"
        if not metrics_path.exists():
            return None
        data = read_json(metrics_path)
        if not isinstance(data, dict):
            return None
        return {
            "run_id": run_id,
            "metrics": data,
            "eval_dir": eval_dir,
            "predictions_path": eval_dir / "predictions.csv",
            "confusion_path": eval_dir / "confusion.png",
            "roc_path": eval_dir / "roc.png",
            "source": data.get("source", "unknown"),
        }

    def get_predictions(self, run_id: str) -> pd.DataFrame | None:
        path = self._run_dir(run_id) / "eval" / "predictions.csv"
        if not path.exists():
            return None
        return pd.read_csv(path)

    def all_evaluations(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for run_id in self.list_runs():
            evaluation = self.load_evaluation(run_id)
            if evaluation is not None:
                rows.append(evaluation)
        return rows

    def get_test_labels(self) -> list[int]:
        data = read_json(self.store_dir / "mock_test_labels.json", [])
        return data if isinstance(data, list) else []

    def test_image(self, index: int) -> Image.Image:
        """Deterministic synthetic 64x64 "cell-like" image for the N2 browser."""
        labels = self.get_test_labels()
        if index < 0 or index >= len(labels):
            raise IndexError("模拟测试图像索引越界。")
        return make_mock_cell(index, int(labels[index]))

    # ------------------------------------------------------------------
    # Prediction contract
    # ------------------------------------------------------------------
    def predict_one(self, image: Image.Image, checkpoint_path: str | Path) -> dict[str, Any]:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError("找不到模型权重 best.pt，请先完成训练或重新选择模型。")
        rgb = image.convert("RGB")
        # When the uploaded PNG is one of this mock test set's synthetic tiles,
        # return exactly the row that A's simulated evaluation wrote.  This
        # keeps the mock demo faithful to the "same weight/image => same
        # class/probabilities" acceptance rule.  Unknown images still receive
        # a deterministic mock answer below.
        try:
            labels = tuple(int(value) for value in self.get_test_labels())
            index = _mock_pixel_hash_lookup(str(self.store_dir), labels).get(
                hashlib.sha256(rgb.tobytes()).hexdigest()
            )
            predictions = self.get_predictions(path.parent.name) if index is not None else None
            if predictions is not None and not predictions.empty:
                rows = predictions[predictions["index"] == index]
                if not rows.empty:
                    row = rows.iloc[0]
                    probs = [float(row[f"p{class_id}"]) for class_id in range(CLASS_COUNT)]
                    class_id = int(np.argmax(probs))
                    return {
                        "class_id": class_id,
                        "label": CLASS_NAMES[class_id],
                        "probs": probs,
                        "confidence": float(max(probs)),
                    }
        except Exception:
            # Any malformed/missing mock evaluation falls back to the generic
            # deterministic mock answer; it must never take down the UI page.
            pass
        digest = hashlib.sha256(rgb.tobytes() + path.as_posix().encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        class_id = rng.randrange(CLASS_COUNT)
        # A peaked distribution; all eight values are returned in fixed
        # class-id order (never reorder the vector itself).
        probs = _peaked_probability(rng, class_id)
        confidence = max(probs)
        return {
            "class_id": int(class_id),
            "label": CLASS_NAMES[class_id],
            "probs": [float(x) for x in probs],
            "confidence": float(confidence),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "label": self.mode_label,
            "store": str(self.store_dir),
            "notice": self.notice,
        }


def _peaked_probability(rng: random.Random, class_id: int) -> list[float]:
    """Random eight-class probability vector with argmax class_id."""
    p = rng.uniform(0.46, 0.97)
    weights = [rng.gammavariate(1.15, 1.0) for _ in range(CLASS_COUNT)]
    weights[class_id] = 0.0
    total = sum(weights) or 1.0
    probs = [0.0] * CLASS_COUNT
    others: list[float] = []
    for j in range(CLASS_COUNT):
        if j == class_id:
            continue
        value = round((1.0 - p) * weights[j] / total, 8)
        probs[j] = value
        others.append(value)
    if p <= max(others, default=0.0) + 0.01:
        p = min(0.995, max(others, default=0.0) + 0.02)
        for j in range(CLASS_COUNT):
            if j != class_id:
                probs[j] = round(probs[j] * (1.0 - p) / max(1e-12, sum(others)), 8)
    probs[class_id] = round(1.0 - sum(probs[j] for j in range(CLASS_COUNT) if j != class_id), 8)
    # Guard rounding: the requested class remains the largest probability.
    if max(range(CLASS_COUNT), key=lambda j: probs[j]) != class_id:
        probs[class_id] = round(max(probs) + 0.01, 8)
        excess = sum(probs) - 1.0
        for j in sorted(range(CLASS_COUNT), key=lambda k: probs[k], reverse=True):
            if j == class_id or excess <= 0:
                continue
            take = min(probs[j], excess)
            probs[j] = round(probs[j] - take, 8)
            excess -= take
    return probs


@lru_cache(maxsize=4)
def _mock_pixel_hash_lookup(store_dir: str, labels: tuple[int, ...]) -> dict[str, int]:
    """Map RGB pixel hashes to mock test indices (lazily built, cached)."""
    lookup: dict[str, int] = {}
    for index, label in enumerate(labels):
        tile = make_mock_cell(index, int(label)).convert("RGB")
        lookup[hashlib.sha256(tile.tobytes()).hexdigest()] = index
    return lookup


def make_mock_cell(index: int, true_class: int, size: int = 64) -> Image.Image:
    """Deterministic synthetic microscopy-like tile; only for the mock UI."""
    rng = np.random.default_rng(100003 + index * 37 + true_class * 17)
    # Different dominant hues per class make the N2 gallery easier to scan.
    base_colours = np.array(
        [
            [148, 74, 180],
            [227, 106, 154],
            [184, 105, 72],
            [202, 122, 160],
            [97, 112, 213],
            [91, 167, 150],
            [219, 115, 72],
            [206, 192, 92],
        ],
        dtype=float,
    )
    colour = base_colours[true_class % len(base_colours)]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cx = size * (0.42 + 0.18 * rng.random())
    cy = size * (0.43 + 0.18 * rng.random())
    stretch = 0.75 + 0.45 * rng.random()
    distance = np.sqrt((xx - cx) ** 2 + ((yy - cy) * stretch) ** 2)
    radius = size * (0.19 + 0.07 * rng.random())
    cell = np.clip(1.0 - distance / radius, 0.0, 1.0) ** 1.1
    halo = np.exp(-((distance - radius) ** 2) / (2 * (size * 0.07) ** 2))
    texture = rng.normal(0, 1, (size, size, 3))
    fine = rng.random((size, size, 3))
    bg = np.array([218.0, 222.0, 218.0])
    image = bg[None, None, :] + texture * 17
    image = image * (1 - 0.18 * halo[..., None])
    image += (colour[None, None, :] * (0.26 + 0.47 * cell[..., None]))
    image += texture * 8 * cell[..., None]
    # A brighter, irregular nucleus and a little granulation.
    nucleus_radius = radius * (0.34 + 0.16 * rng.random())
    nucleus = np.exp(-((distance - 0) ** 2) / (2 * nucleus_radius**2))
    image += np.array([30.0, 22.0, 28.0])[None, None, :] * nucleus[..., None]
    dots = rng.random((size, size)) > 0.975
    image[dots] += rng.normal(0, 22, (int(dots.sum()), 3))
    image += fine * 7
    image = np.clip(image, 0, 255).astype(np.uint8)
    pil = Image.fromarray(image, mode="RGB").filter(ImageFilter.GaussianBlur(0.35))
    return pil


if __name__ == "__main__":  # small manual smoke test: python -m ui.mock_backend
    backend = MockBackend()
    print(json.dumps(backend.list_runs(), ensure_ascii=False))
    print(json.dumps(backend.status("demo_M1"), ensure_ascii=False, indent=2))
