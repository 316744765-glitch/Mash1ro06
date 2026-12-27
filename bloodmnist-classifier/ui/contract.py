"""Shared contract constants and deterministic mock curve generation.

The values in this module follow the group's v2.0 interface.  They are also
used by the local mock so that the UI can be built before the model team's
files arrive.  Nothing here reads or writes a real training artefact.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from typing import Any

# Fixed class order from the data contract: the index IS the class id.
CLASS_NAMES = (
    "嗜碱性粒细胞",
    "嗜酸性粒细胞",
    "幼红细胞",
    "未成熟粒细胞",
    "淋巴细胞",
    "单核细胞",
    "中性粒细胞",
    "血小板",
)
CLASS_NAMES_EN = (
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature granulocyte",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
)
CLASS_COUNT = 8
SPLIT_SIZES = {"train": 11959, "val": 1712, "test": 3421}

REQUIRED_CONFIG_KEYS = (
    "model_id",
    "lr",
    "optimizer",
    "activation",
    "batch_size",
    "epochs",
    "seed",
)
HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "val_macro_f1",
    "seconds",
)
PREDICTION_COLUMNS = ("index", "y_true", "y_pred") + tuple(
    f"p{i}" for i in range(CLASS_COUNT)
)

ACTIVE_STATES = {"RUNNING", "PAUSING", "PAUSED", "STOPPING"}
TERMINAL_STATES = {"STOPPED", "DONE", "ERROR"}
STATE_LABELS = {
    "IDLE": "暂无任务",
    "RUNNING": "训练中",
    "PAUSING": "正在暂停",
    "PAUSED": "已暂停",
    "STOPPING": "正在停止",
    "STOPPED": "已停止",
    "DONE": "已完成",
    "ERROR": "异常",
}
STATE_ICONS = {
    "IDLE": "○",
    "RUNNING": "▶",
    "PAUSING": "◐",
    "PAUSED": "Ⅱ",
    "STOPPING": "■",
    "STOPPED": "■",
    "DONE": "✓",
    "ERROR": "!",
}
STATE_TONES = {
    "IDLE": "neutral",
    "RUNNING": "blue",
    "PAUSING": "amber",
    "PAUSED": "amber",
    "STOPPING": "amber",
    "STOPPED": "neutral",
    "DONE": "green",
    "ERROR": "red",
}

MODEL_INFO: dict[str, dict[str, Any]] = {
    "M1": {
        "name": "两层卷积 CNN",
        "short": "两层卷积",
        "summary": "两层卷积 · 通道 32 → 64",
        "defaults": {
            "model_id": "M1",
            "lr": 0.001,
            "optimizer": "Adam",
            "activation": "ReLU",
            "batch_size": 64,
            "epochs": 30,
            "seed": 42,
        },
    },
    "M2": {
        "name": "带 BN 与 Dropout 的三层 CNN",
        "short": "三层卷积 + BN",
        "summary": "三层卷积 · 32 → 64 → 128 · BN + Dropout 0.3",
        "defaults": {
            "model_id": "M2",
            "lr": 0.001,
            "optimizer": "Adam",
            "activation": "ReLU",
            "batch_size": 64,
            "epochs": 30,
            "seed": 42,
        },
    },
    "M3": {
        "name": "带残差的五层 CNN",
        "short": "五层卷积 + 残差",
        "summary": "五层卷积 · 32 → 64 → 128 → 128 → 256 · 残差",
        "defaults": {
            "model_id": "M3",
            "lr": 0.0005,
            "optimizer": "AdamW",
            "activation": "GELU",
            "batch_size": 64,
            "epochs": 30,
            "seed": 42,
        },
    },
    "M4": {
        "name": "预训练 ResNet18（可选）",
        "short": "ResNet18 迁移学习",
        "summary": "预训练 ResNet18 · 先训分类头再微调末层 · 可选",
        "defaults": {
            "model_id": "M4",
            "lr": 0.0001,
            "optimizer": "AdamW",
            "activation": "ReLU",
            "batch_size": 32,
            "epochs": 30,
            "seed": 42,
        },
    },
}

# The required comparison set is M1-M3.  M4 stays in the contract for the
# real adapter, but is deliberately not offered in the mock control panel.
MODEL_CHOICES = ("M1", "M2", "M3")
OPTIMIZER_CHOICES = ("Adam", "AdamW")
ACTIVATION_CHOICES = ("ReLU", "GELU")

# Simulated epoch durations are also the basis for history.csv's seconds.
# Larger models take visibly longer, which makes the N3 budget filter useful.
MOCK_BASE_SECONDS = {"M1": 0.42, "M2": 0.62, "M3": 0.86, "M4": 1.2}

_PROFILES = {
    "M1": {
        "val_acc": 0.911,
        "train_acc": 0.942,
        "val_floor": 0.205,
        "val_span": 0.57,
        "train_floor": 0.13,
    },
    "M2": {
        "val_acc": 0.930,
        "train_acc": 0.957,
        "val_floor": 0.165,
        "val_span": 0.60,
        "train_floor": 0.10,
    },
    "M3": {
        "val_acc": 0.950,
        "train_acc": 0.974,
        "val_floor": 0.13,
        "val_span": 0.62,
        "train_floor": 0.075,
    },
    "M4": {
        "val_acc": 0.958,
        "train_acc": 0.983,
        "val_floor": 0.11,
        "val_span": 0.58,
        "train_floor": 0.06,
    },
}


def default_config(model_id: str) -> dict[str, Any]:
    """Return a fresh copy of the defaults for one model."""
    return copy.deepcopy(MODEL_INFO[model_id]["defaults"])


def config_signature(config: dict[str, Any]) -> str:
    """A stable short fingerprint used only to vary mock curves."""
    payload = json.dumps(
        {
            "model_id": config["model_id"],
            "lr": float(config["lr"]),
            "optimizer": config["optimizer"],
            "activation": config["activation"],
            "batch_size": int(config["batch_size"]),
            "epochs": int(config["epochs"]),
            "seed": int(config["seed"]),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_run_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate the six required fields of a v2.0 training config."""
    if not isinstance(config, dict):
        raise ValueError("配置必须是字典。")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError("配置缺少必填字段：" + "、".join(missing))
    model_id = str(config["model_id"]).upper()
    if model_id not in MODEL_INFO:
        raise ValueError(f"未知模型：{config['model_id']}；只支持 M1–M4。")
    try:
        lr = float(config["lr"])
        batch_size = int(config["batch_size"])
        epochs = int(config["epochs"])
        seed = int(config["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError("lr、batch_size、epochs、seed 必须是数值。") from exc
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("学习率 lr 必须是大于 0 的有限数值。")
    if batch_size <= 0:
        raise ValueError("batch_size 必须是正整数。")
    if epochs <= 0:
        raise ValueError("epochs 必须是正整数。")
    optimizer = str(config["optimizer"])
    activation = str(config["activation"])
    if optimizer not in OPTIMIZER_CHOICES:
        raise ValueError("optimizer 只能是 Adam 或 AdamW。")
    if activation not in ACTIVATION_CHOICES:
        raise ValueError("activation 只能是 ReLU 或 GELU。")
    if model_id == "M4" and activation != "ReLU":
        raise ValueError("M4 只允许 ReLU。")
    return {
        "model_id": model_id,
        "lr": lr,
        "optimizer": optimizer,
        "activation": activation,
        "batch_size": batch_size,
        "epochs": epochs,
        "seed": seed,
    }


def config_document(config: dict[str, Any]) -> dict[str, Any]:
    """A mock analogue of runs/<run_id>/config.json (fixed + extra metadata)."""
    doc = validate_run_config(config)
    doc.update(
        {
            "is_mock": True,
            "device": "CPU（模拟）",
            "preprocess_version": "2.0-sim",
            "class_names": list(CLASS_NAMES),
            "data_contract": {
                "train": SPLIT_SIZES["train"],
                "val": SPLIT_SIZES["val"],
                "test": SPLIT_SIZES["test"],
                "image_shape": [64, 64, 3],
                "data_source": "模拟样例，非 BloodMNIST 实测结果",
            },
        }
    )
    return doc


def _round_clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return round(max(lo, min(hi, value)), 4)


def generate_history(config: dict[str, Any], nonce: str = "") -> list[dict[str, Any]]:
    """Create deterministic, plausible mock curves for the UI only.

    The real project must replace these with training history written by B.
    val_loss has one strict minimum at ``peak``; after that, mild overfitting
    makes the best checkpoint land before the final round.
    """
    cfg = validate_run_config(config)
    model_id = cfg["model_id"]
    n = cfg["epochs"]
    digest = hashlib.sha256(
        (config_signature(cfg) + "|" + nonce).encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    profile = _PROFILES[model_id]
    base = default_config(model_id)

    # Slightly de-rate configurations that move far away from the model's
    # reference recipe.  This is illustrative only, not a scientific claim.
    lr_ratio = max(cfg["lr"] / float(base["lr"]), 1e-12)
    penalty = min(0.045, abs(math.log2(lr_ratio)) * 0.012)
    if cfg["optimizer"] != base["optimizer"]:
        penalty += 0.002
    if cfg["activation"] != base["activation"] and model_id != "M4":
        penalty += 0.002
    if cfg["batch_size"] != base["batch_size"]:
        penalty += 0.002
    penalty = min(penalty, 0.08)

    peak = max(1, min(n, round(n * rng.uniform(0.42, 0.60))))
    denom_val = max(1e-9, 1.0 - math.exp(-3.3))
    denom_tr = max(1e-9, 1.0 - math.exp(-3.2))
    base_sec = MOCK_BASE_SECONDS[model_id]

    rows: list[dict[str, Any]] = []
    for epoch in range(1, n + 1):
        if epoch <= peak:
            phase = (epoch - 1) / max(1, peak - 1)
            val_progress = (1.0 - math.exp(-3.3 * phase)) / denom_val
            val_loss = profile["val_floor"] + profile["val_span"] * (
                1.0 - val_progress
            )
            over = 0.0
        else:
            val_loss = profile["val_floor"]
            over = ((epoch - peak) / max(1, n - peak)) ** 1.15
            # Always move upward after the best epoch (no second minimum).
            val_loss += (0.018 + 0.115 * over) * rng.uniform(0.88, 1.12)
        val_loss *= 1.0 + penalty

        train_progress = (1.0 - math.exp(-3.2 * epoch / peak)) / denom_tr
        train_progress = min(1.0, train_progress + max(0, epoch - peak) * 0.0006)
        train_acc = (profile["train_acc"] - penalty) * train_progress
        train_acc += rng.uniform(-0.0018, 0.0018)
        train_loss = profile["train_floor"] + 0.90 * math.exp(
            -3.4 * epoch / peak
        ) + rng.uniform(0.0, 0.008)
        train_loss *= 1.0 + penalty

        if epoch <= peak:
            val_acc = (profile["val_acc"] - penalty) * val_progress
            val_acc += rng.uniform(-0.002, 0.002)
            val_f1 = val_acc - 0.009 - rng.uniform(0.0, 0.004)
        else:
            val_acc = (profile["val_acc"] - penalty) - 0.035 * over
            val_acc += rng.uniform(-0.002, 0.002)
            val_f1 = val_acc - 0.011 - 0.012 * over + rng.uniform(-0.001, 0.001)

        rows.append(
            {
                "epoch": epoch,
                "train_loss": round(max(0.01, train_loss), 4),
                "val_loss": round(max(0.01, val_loss), 4),
                "train_acc": _round_clip(train_acc, 0.0, 0.9999),
                "val_acc": _round_clip(val_acc, 0.0, 0.9999),
                "val_macro_f1": _round_clip(val_f1, 0.0, 0.9999),
                "seconds": round(base_sec * rng.uniform(0.93, 1.07), 2),
            }
        )
    return rows


def steps_per_epoch(config: dict[str, Any]) -> int:
    return math.ceil(SPLIT_SIZES["train"] / int(config["batch_size"]))


def best_row(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    """best.pt follows the strict validation-loss minimum."""
    if not history:
        return None
    return min(history, key=lambda row: (float(row["val_loss"]), int(row["epoch"])))


def format_percent(value: Any) -> str:
    if value is None:
        return "待实测"
    return f"{float(value) * 100:.2f}%"


def format_metric(value: Any) -> str:
    if value is None:
        return "待实测"
    return f"{float(value):.4f}"


def method_note() -> str:
    return (
        "按 v2.0 接口约定，界面只读取后端返回值；完整评估以 A 的 eval/ 为准，"
        "缺失项统一显示“待实测”。"
    )
