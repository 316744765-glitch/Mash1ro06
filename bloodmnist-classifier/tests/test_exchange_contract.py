"""First-round handoff: the C config is a real export and passes check.py C."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ui.contract import REQUIRED_CONFIG_KEYS, validate_run_config


ROOT = Path(__file__).resolve().parents[1]


def test_exchange_config_is_valid_c_output() -> None:
    config = json.loads((ROOT / "exchange" / "config.json").read_text(encoding="utf-8"))
    assert tuple(config) == REQUIRED_CONFIG_KEYS
    validate_run_config(config)
    assert config == {
        "model_id": "M1",
        "lr": 0.001,
        "optimizer": "Adam",
        "activation": "ReLU",
        "batch_size": 4,
        "epochs": 2,
        "seed": 42,
    }


def test_exchange_config_passes_original_checker() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "check.py"), "C"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS C C config.json" in result.stdout


def test_exchange_contract_rejects_bad_activation() -> None:
    bad = {
        "model_id": "M4",
        "lr": 0.001,
        "optimizer": "Adam",
        "activation": "GELU",
        "batch_size": 4,
        "epochs": 2,
        "seed": 42,
    }
    try:
        validate_run_config(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("M4 must only accept ReLU")
