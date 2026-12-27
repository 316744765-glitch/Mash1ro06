r"""Exercise the real training control on an isolated copy of ``runs/``.

Run from an isolated project copy that contains control.py, train.py, data,
artifacts and runs/.  Never point this script at the delivered project root:
it starts a real (tiny) training run and writes new run_004/run_005 records.

    cd .control_test_root
    ..\.venv\Scripts\python.exe ..\tools\run_control_copy_smoke.py
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path.cwd().resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import control  # noqa: E402
import psutil  # noqa: E402


def wait_for(predicate, timeout: float, label: str, run_id: str = "run_004"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = control.status(run_id)
        if predicate(last):
            print("WAIT_OK", label, json.dumps(last, ensure_ascii=False))
            return last
        time.sleep(0.05)
    raise TimeoutError(f"等待超时：{label}；最后状态={last}")


def db_row(run_id: str):
    with sqlite3.connect(ROOT / "runs" / "control.db") as connection:
        connection.row_factory = sqlite3.Row
        return dict(
            connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        )


def history_rows(run_id: str):
    path = ROOT / "runs" / run_id / "history.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def wait_pid_gone(pid: int, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        time.sleep(0.05)
    return False


assert control.ROOT == ROOT and ROOT.name == ".control_test_root", (
    "必须在隔离副本 .control_test_root 中运行，拒绝触碰正式 runs。"
)
print("ISOLATED_ROOT", ROOT)
originals = control.list_runs()
print("ORIGINAL_RUNS", originals)
assert set(originals) == {"run_001", "run_002", "run_003"}
for original in originals:
    state = control.status(original)
    assert state["state"] == "DONE" and state["step"] == state["total_steps"] == 5610

# All three original rows are DONE -> a new experiment must be allowed.
cfg = {
    "model_id": "M1",
    "lr": 0.001,
    "optimizer": "Adam",
    "activation": "ReLU",
    "batch_size": 1024,
    "epochs": 4,
    "seed": 42,
}
run_id = control.start(cfg)
print("START", run_id)
assert run_id == "run_004"
print("AFTER_START", json.dumps(control.status(run_id), ensure_ascii=False))

wait_for(lambda s: s["step"] >= 1, 120, "first training step")
control.send(run_id, "pause")
after_send = control.status(run_id)
print("AFTER_PAUSE_SEND", json.dumps(after_send, ensure_ascii=False))
assert after_send["state"] in {"PAUSING", "PAUSED"}

paused = wait_for(lambda s: s["state"] == "PAUSED", 180, "PAUSED")
paused_step, paused_epoch = paused["step"], paused["epoch"]
pause_path = ROOT / "runs" / run_id / "pause.pt"
print("PAUSE_FILE", pause_path.exists(), pause_path.stat().st_size if pause_path.exists() else None)
assert pause_path.is_file() and pause_path.stat().st_size > 0
pid = db_row(run_id)["pid"]
print("PAUSED_PID_GONE", wait_pid_gone(int(pid)))
time.sleep(1.0)
assert control.status(run_id)["step"] == paused_step
print("PAUSED_EVIDENCE", {"epoch": paused_epoch, "step": paused_step, "pid": pid})

# Resume from pause.pt and wait for epoch 1 to complete, proving the epoch is
# appended exactly once after restoring the mid-epoch checkpoint.
control.send(run_id, "resume")
print("AFTER_RESUME_SEND", json.dumps(control.status(run_id), ensure_ascii=False))
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    current = control.status(run_id)
    rows = history_rows(run_id)
    if rows:
        break
    if current["state"] not in {"RUNNING"}:
        print("UNEXPECTED_ON_RESUME", current)
    time.sleep(0.1)
else:
    raise TimeoutError("恢复后未等到第 1 轮 history 记录")
resumed_epoch1 = control.status(run_id)
rows = history_rows(run_id)
print("AFTER_EPOCH1", json.dumps(resumed_epoch1, ensure_ascii=False), "history_rows", len(rows))
print("HISTORY_EPOCHS", [r["epoch"] for r in rows])
assert len(rows) == 1 and int(rows[0]["epoch"]) == 1
assert resumed_epoch1["step"] > paused_step
assert resumed_epoch1["state"] == "RUNNING", resumed_epoch1

# Stop the resumed process while it is running.  The worker may check the
# command at the next batch boundary or at the epoch boundary.
control.send(run_id, "stop")
print("AFTER_STOP_SEND", json.dumps(control.status(run_id), ensure_ascii=False))
stopped = wait_for(lambda s: s["state"] == "STOPPED", 180, "STOPPED")
stopped_step = stopped["step"]
print("STOPPED_EVIDENCE", json.dumps(stopped, ensure_ascii=False))
print("STOPPED_PID_GONE", wait_pid_gone(int(db_row(run_id)["pid"] or 0)))
time.sleep(1.0)
assert control.status(run_id)["step"] == stopped_step
rows = history_rows(run_id)
print("FINAL_HISTORY_EPOCHS", [r["epoch"] for r in rows])
assert [int(r["epoch"]) for r in rows] == [1]
assert stopped_step >= resumed_epoch1["step"]

# A STOPPED run cannot resume (per contract), then a fresh run may start.
try:
    control.send(run_id, "resume")
except ValueError as exc:
    print("STOPPED_RESUME_REJECTED", str(exc))
else:
    raise AssertionError("STOPPED 任务不应允许 resume")

next_id = control.start({**cfg, "epochs": 1})
print("RESTART_AFTER_STOP", next_id)
assert next_id == "run_005"
wait_for(lambda s: s["step"] >= 1, 120, "run_005 first step", run_id=next_id)
control.send(next_id, "pause")
wait_for(lambda s: s["state"] == "PAUSED", 180, "run_005 PAUSED", run_id=next_id)
control.send(next_id, "stop")  # PAUSED -> STOPPED directly
final = control.status(next_id)
print("PAUSED_STOPPED_DIRECTLY", json.dumps(final, ensure_ascii=False))
assert final["state"] == "STOPPED"
print("FINAL_RUNS", control.list_runs())
print("CONTROL_COPY_SMOKE_PASSED")
