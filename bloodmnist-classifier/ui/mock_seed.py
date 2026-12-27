"""Build a self-contained mock experiment store for UI development.

This is NOT BloodMNIST training or evaluation output.  The images, labels,
predictions and metrics here are deterministic fabrications whose only purpose
is to exercise the real interface before teammates deliver their modules.
"""

from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contract import (
    CLASS_NAMES,
    CLASS_NAMES_EN,
    CLASS_COUNT,
    MODEL_CHOICES,
    PREDICTION_COLUMNS,
    SPLIT_SIZES,
    best_row,
    config_document,
    default_config,
    generate_history,
)

MOCK_NOTICE = "模拟数据，仅用于界面开发与验收流程演练；不代表 BloodMNIST 实测成绩，不用于医疗诊断。"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows may briefly deny the rename while another thread is opening the
    # previous file (notably in Streamlit's fragment auto-refresh).  Retrying
    # keeps the atomic replace semantics without turning a millisecond race
    # into an intermittent ``PermissionError``.
    last_error: PermissionError | None = None
    for _ in range(40):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.025)
    assert last_error is not None
    raise last_error


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _demo_test_labels() -> list[int]:
    """Fixed simulated test set: 3421 labels, unequal class support."""
    counts = [365, 310, 320, 260, 460, 300, 590, 816]
    assert sum(counts) == SPLIT_SIZES["test"]
    rng = random.Random(20260528)
    labels = [label for label, count in enumerate(counts) for _ in range(count)]
    rng.shuffle(labels)
    return labels


# For simulated mistakes, prefer plausible neighbours rather than pretending
# to quantify real clinical confusion structure.
_WRONG = {
    0: [1, 6, 2],
    1: [6, 0, 2],
    2: [3, 4, 5],
    3: [2, 6, 0],
    4: [2, 5, 6],
    5: [4, 2, 6],
    6: [1, 5, 3],
    7: [2, 4, 1],
}


def _binary_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Rank/Mann-Whitney AUC with average ranks for ties."""
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        return None
    # Mann-Whitney U uses ascending score ranks: the highest score gets the
    # largest rank.  Sorting descending here would return 1 - AUC.
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2.0
        i = j
    rank_sum = float(ranks[sorted_y == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def _roc_points(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC curve starting at (0,0), ending at (1,1), with ties grouped."""
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    distinct = np.where(np.diff(sorted_scores) != 0)[0] + 1
    ends = np.r_[distinct, len(scores)]
    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)
    tps = tps[ends - 1]
    fps = fps[ends - 1]
    tpr = np.r_[0.0, tps / max(1, int(sorted_y.sum()))]
    fpr = np.r_[0.0, fps / max(1, int((1 - sorted_y).sum()))]
    return fpr, tpr


def compute_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Compute the metrics v2.0 promises, without an sklearn dependency."""
    truth = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    n = len(truth)
    per_class: list[dict[str, Any]] = []
    auc_values: list[float | None] = []
    for class_id in range(CLASS_COUNT):
        t = truth == class_id
        p = predicted == class_id
        tp = int(np.sum(t & p))
        fp = int(np.sum(~t & p))
        fn = int(np.sum(t & ~p))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        auc = _binary_auc(t.astype(int), probs[:, class_id])
        auc_values.append(auc)
        per_class.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "precision": round(float(precision), 6),
                "recall": round(float(recall), 6),
                "f1": round(float(f1), 6),
                "support": int(t.sum()),
                "auc": None if auc is None else round(float(auc), 6),
            }
        )
    accuracy = float(np.mean(truth == predicted)) if n else 0.0
    macro_f1 = float(np.mean([c["f1"] for c in per_class]))
    supports = np.array([c["support"] for c in per_class], dtype=float)
    weighted_f1 = (
        float(np.sum(np.array([c["f1"] for c in per_class]) * supports) / supports.sum())
        if supports.sum()
        else 0.0
    )
    auc_usable = [auc for auc in auc_values if auc is not None]
    macro_auc = float(np.mean(auc_usable)) if auc_usable else None
    return {
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "macro_auc": None if macro_auc is None else round(macro_auc, 6),
        "n_samples": int(n),
        "per_class": per_class,
    }


def confusion_matrix(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> np.ndarray:
    truth = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    cm = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=int)
    for t, p in zip(truth, predicted):
        if 0 <= t < CLASS_COUNT and 0 <= p < CLASS_COUNT:
            cm[t, p] += 1
    return cm


def _plot_confusion(cm: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_pct = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(9.5, 7.8), dpi=160)
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(CLASS_COUNT):
        for j in range(CLASS_COUNT):
            text = f"{cm[i, j]}\n{row_pct[i, j] * 100:.1f}%"
            color = "white" if row_pct[i, j] > 0.52 else "#152b3f"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.4, color=color)
    labels = [f"{i}  {CLASS_NAMES_EN[i]}" for i in range(CLASS_COUNT)]
    ax.set_xticks(range(CLASS_COUNT), labels=labels, rotation=28, ha="right", fontsize=8)
    ax.set_yticks(range(CLASS_COUNT), labels=labels, fontsize=8)
    # Chart text stays ASCII so the PNG renders identically on machines
    # without a CJK Matplotlib font.  The Chinese class names are in the app.
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(
        "MOCK confusion matrix · row: true / column: predicted\n"
        "Each cell shows count and row percentage · NOT real BloodMNIST results",
        fontsize=11.5,
        pad=12,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized percentage")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc(y_true: np.ndarray, probabilities: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.8, 6.5), dpi=160)
    colors = plt.cm.tab10(np.linspace(0.02, 0.92, CLASS_COUNT))
    for c in range(CLASS_COUNT):
        y_bin = (y_true == c).astype(int)
        fpr, tpr = _roc_points(y_bin, probabilities[:, c])
        auc = _binary_auc(y_bin, probabilities[:, c])
        short = CLASS_NAMES_EN[c].replace("Immature granulocyte", "Immature gran.")
        ax.plot(
            fpr,
            tpr,
            color=colors[c],
            linewidth=1.8,
            label=f"{c} {short}  AUC {auc:.3f}",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#99a3ad", linewidth=1.0, label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title(
        "MOCK one-vs-rest ROC curves\nSimulated probabilities · NOT real BloodMNIST results",
        fontsize=11.5,
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.95)
    ax.grid(alpha=0.22, linestyle=":")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _make_sample_probabilities(
    rng: random.Random, predicted: int, true_class: int, correct: bool
) -> list[float]:
    """A peaked eight-way distribution whose argmax is ``predicted``."""
    p = rng.uniform(0.68, 0.985) if correct else rng.uniform(0.43, 0.94)
    weights = [rng.gammavariate(1.15, 1.0) for _ in range(CLASS_COUNT)]
    weights[predicted] = 0.0
    if not correct:
        weights[true_class] *= 1.5
    total = sum(weights) or 1.0
    others = {j: (1.0 - p) * weights[j] / total for j in range(CLASS_COUNT) if j != predicted}
    biggest = max(others.values()) if others else 0.0
    if p <= biggest + 0.012:
        p = min(0.995, biggest + 0.025)
        others = {j: (1.0 - p) * weights[j] / total for j in range(CLASS_COUNT) if j != predicted}

    vector = [0.0] * CLASS_COUNT
    for j, value in others.items():
        vector[j] = round(value, 8)
    vector[predicted] = round(1.0 - sum(vector), 8)
    # Final guard: rounding must never change the argmax used for class_id.
    if max(range(CLASS_COUNT), key=lambda j: vector[j]) != predicted:
        vector[predicted] = round(max(vector) + 0.01, 8)
        excess = sum(vector) - 1.0
        # Trim from the second-largest probabilities, never below predicted.
        order = sorted(
            (j for j in range(CLASS_COUNT) if j != predicted),
            key=lambda j: vector[j],
            reverse=True,
        )
        for j in order:
            take = min(vector[j], max(0.0, excess))
            vector[j] = round(vector[j] - take, 8)
            excess -= take
            if excess <= 1e-10:
                break
        vector[predicted] = round(1.0 - sum(vector[j] for j in range(CLASS_COUNT) if j != predicted), 8)
    return vector


def write_eval_files(
    store_dir: Path,
    run_id: str,
    config: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write simulated eval/ artefacts using the v2.0 filenames and columns."""
    run_dir = store_dir / "runs" / run_id
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    labels_path = store_dir / "mock_test_labels.json"
    labels = read_json(labels_path)
    if not isinstance(labels, list) or len(labels) != SPLIT_SIZES["test"]:
        labels = _demo_test_labels()
        write_json(labels_path, labels)
    n = len(labels)
    best = best_row(history)
    if best is None:
        raise ValueError("没有可评估的模拟训练记录。")
    rng = random.Random(
        int(config.get("seed", 42)) * 1009 + sum(ord(c) for c in run_id) + 1729
    )
    target_acc = min(0.985, max(0.80, float(best["val_acc"]) - rng.uniform(0.004, 0.016)))
    n_correct = int(round(target_acc * n))
    correct_indices = set(rng.sample(range(n), k=n_correct))

    rows: list[dict[str, Any]] = []
    y_pred: list[int] = []
    for i, true_class in enumerate(labels):
        is_correct = i in correct_indices
        if is_correct:
            pred = true_class
        else:
            candidates = [c for c in _WRONG[true_class] if c != true_class]
            pred = rng.choice(candidates)
        y_pred.append(pred)
        probs = _make_sample_probabilities(rng, pred, true_class, is_correct)
        rows.append({"index": i, "y_true": true_class, "y_pred": pred, **{f"p{j}": probs[j] for j in range(CLASS_COUNT)}})

    frame = pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))
    frame.to_csv(eval_dir / "predictions.csv", index=False)
    probabilities = frame[[f"p{i}" for i in range(CLASS_COUNT)]].to_numpy(dtype=float)
    y_true_array = frame["y_true"].to_numpy(dtype=int)
    y_pred_array = frame["y_pred"].to_numpy(dtype=int)
    metrics = compute_metrics(y_true_array, y_pred_array, probabilities)
    metrics["source"] = "mock"
    metrics["note"] = MOCK_NOTICE
    write_json(eval_dir / "metrics.json", metrics)
    _plot_confusion(confusion_matrix(y_true_array, y_pred_array), eval_dir / "confusion.png")
    _plot_roc(y_true_array, probabilities, eval_dir / "roc.png")
    # Keep eval/ to the four files agreed in the task book. Mock identity is
    # already explicit in metrics.json via {"source": "mock"}.
    return metrics


def _checkpoint_placeholder(path: Path, run_id: str, config: dict[str, Any], history_row: dict[str, Any]) -> None:
    write_json(
        path,
        {
            "mock": True,
            "notice": "This is a JSON placeholder, not a PyTorch checkpoint.",
            "run_id": run_id,
            "config": config,
            "epoch": history_row["epoch"],
            "val_loss": history_row["val_loss"],
        },
    )


def ensure_mock_store(store_dir: str | Path) -> Path:
    """Create the simulated store once; subsequent calls keep user runs."""
    store = Path(store_dir)
    control_path = store / "mock_control.json"
    existing = read_json(control_path)
    if isinstance(existing, dict) and isinstance(existing.get("runs"), dict):
        return store

    store.mkdir(parents=True, exist_ok=True)
    if not (store / "mock_test_labels.json").exists():
        write_json(store / "mock_test_labels.json", _demo_test_labels())
    (store / "runs").mkdir(parents=True, exist_ok=True)

    registry: dict[str, dict[str, Any]] = {}
    now = utc_now()
    for model_id in MODEL_CHOICES:
        run_id = f"demo_{model_id}"
        cfg = default_config(model_id)
        doc = config_document(cfg)
        doc["run_id"] = run_id
        doc["source"] = "mock"
        history = generate_history(cfg, nonce=run_id)
        run_dir = store / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "config.json", doc)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        write_json(run_dir / "mock_history_plan.json", history)
        best = best_row(history)
        assert best is not None
        last = history[-1]
        _checkpoint_placeholder(run_dir / "latest.pt", run_id, doc, last)
        _checkpoint_placeholder(run_dir / "best.pt", run_id, doc, best)
        metrics = write_eval_files(store, run_id, cfg, history)
        registry[run_id] = {
            "run_id": run_id,
            "state": "DONE",
            "completed_epochs": len(history),
            "epoch": len(history),
            "step": len(history) * math.ceil(SPLIT_SIZES["train"] / cfg["batch_size"]),
            "total_steps": len(history) * math.ceil(SPLIT_SIZES["train"] / cfg["batch_size"]),
            "total_epochs": cfg["epochs"],
            "message": "模拟演示任务已完成（非真实训练）。",
            "created_at": now,
            "started_at": now,
            "finished_at": now,
            "last_tick_at": None,
            "pause_requested": False,
            "stop_requested": False,
            "is_demo": True,
            "source": "mock",
            "best_epoch": int(best["epoch"]),
            "best_val_loss": float(best["val_loss"]),
            "mock_metrics_accuracy": metrics["accuracy"],
        }

    write_json(
        control_path,
        {
            "version": "1",
            "mode": "mock",
            "created_at": now,
            "next_run_number": 1,
            "runs": registry,
            "events": [],
        },
    )
    return store
