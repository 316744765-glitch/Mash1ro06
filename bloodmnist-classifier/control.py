"""组员 B：训练控制（SQLite 状态/指令 + 独立训练进程）。

接口（任务书第 5 页）：
    control.start(config) -> run_id
    control.send(run_id, action) -> None       action: pause / resume / stop
    control.status(run_id) -> dict
    control.list_runs() -> list[str]

状态：RUNNING / PAUSING / PAUSED / STOPPING / STOPPED / DONE / ERROR
页面关闭或刷新不影响训练进程；真实状态存于 runs/control.db。
"""
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch

from models import normalize_config, validate_config
from train import dataset_size, load_preprocess_for_source, resolve_data_source

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
DB_PATH = RUNS_DIR / "control.db"
ACTIVE_STATES = ("RUNNING", "PAUSING", "PAUSED", "STOPPING")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _connect():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            pid INTEGER,
            epoch INTEGER DEFAULT 0,
            step INTEGER DEFAULT 0,
            total_steps INTEGER DEFAULT 0,
            message TEXT DEFAULT '',
            created_at TEXT,
            updated_at TEXT
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS commands (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            action TEXT NOT NULL,
            consumed INTEGER DEFAULT 0,
            created_at TEXT
        )"""
    )
    return conn


def _update(run_id, **fields):
    if not fields:
        return
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k}=?" for k in fields)
    conn = _connect()
    try:
        conn.execute(f"UPDATE runs SET {cols} WHERE run_id=?",
                     (*fields.values(), run_id))
    finally:
        conn.close()


def _next_run_id(conn):
    max_num = 0
    for row in conn.execute("SELECT run_id FROM runs").fetchall():
        rid = row["run_id"]
        if rid.startswith("run_"):
            try:
                max_num = max(max_num, int(rid[4:]))
            except ValueError:
                pass
    return f"run_{max_num + 1:03d}"


def _spawn(run_id, resume=False):
    run_dir = RUNS_DIR / run_id
    cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--run-id", run_id]
    if resume:
        cmd.append("--resume")
    log_path = run_dir / "train.log"
    with log_path.open("ab") as log:
        kwargs = dict(cwd=str(ROOT), stdin=subprocess.DEVNULL,
                      stdout=log, stderr=subprocess.STDOUT)
        if os.name == "nt":
            # 独立进程组：页面/父进程 Ctrl+C 不把训练进程一起带走
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(cmd, **kwargs)
    return proc.pid


def start(config):
    """校验配置、创建 run 目录、启动独立训练进程；返回 run_id。"""
    cfg = normalize_config(config)
    validate_config(cfg)

    source = resolve_data_source()
    preprocess = load_preprocess_for_source(source)
    n_train = dataset_size(source, cfg["model_id"])
    steps_per_epoch = (n_train + cfg["batch_size"] - 1) // cfg["batch_size"]
    total_steps = cfg["epochs"] * steps_per_epoch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    saved = dict(cfg)
    saved.update({
        "data_source": source,
        "preprocess": preprocess,
        "device": device,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
    })

    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        active = conn.execute(
            "SELECT run_id, state FROM runs WHERE state IN ('RUNNING','PAUSING','PAUSED','STOPPING') "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if active:
            conn.execute("ROLLBACK")
            raise RuntimeError(
                f"已有任务 {active['run_id']} 正在运行或暂停（{active['state']}），"
                f"请先继续或停止后再新建训练"
            )
        run_id = _next_run_id(conn)
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        tmp = run_dir / "config.json.tmp"
        tmp.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, run_dir / "config.json")
        conn.execute(
            "INSERT INTO runs(run_id, state, pid, epoch, step, total_steps, message, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (run_id, "RUNNING", None, 1, 0, total_steps, "启动中", _now(), _now()),
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()

    try:
        pid = _spawn(run_id, resume=False)
    except Exception as exc:
        _update(run_id, state="ERROR", message=f"启动训练进程失败: {exc}")
        raise
    _update(run_id, pid=pid, state="RUNNING", message="训练中")
    return run_id


def send(run_id, action):
    """提交 pause/resume/stop；返回只代表请求已提交，实际状态请查 status。"""
    if action not in ("pause", "resume", "stop"):
        raise ValueError(f"无效操作: {action}，只允许 pause、resume、stop")

    spawn_resume = False
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            conn.execute("ROLLBACK")
            raise ValueError(f"未知任务: {run_id}")
        state = row["state"]

        if action == "pause":
            if state != "RUNNING":
                conn.execute("ROLLBACK")
                raise ValueError(f"当前状态 {state} 不能暂停")
            conn.execute(
                "UPDATE runs SET state='PAUSING', message='暂停请求已提交，等待本批结束', updated_at=? "
                "WHERE run_id=?", (_now(), run_id))
            conn.execute(
                "INSERT INTO commands(run_id, action, consumed, created_at) VALUES(?,?,0,?)",
                (run_id, "pause", _now()))

        elif action == "stop":
            if state == "RUNNING":
                conn.execute(
                    "UPDATE runs SET state='STOPPING', message='停止请求已提交，等待本批结束', updated_at=? "
                    "WHERE run_id=?", (_now(), run_id))
                conn.execute(
                    "INSERT INTO commands(run_id, action, consumed, created_at) VALUES(?,?,0,?)",
                    (run_id, "stop", _now()))
            elif state == "PAUSED":
                conn.execute(
                    "UPDATE runs SET state='STOPPED', message='已停止（保留 pause.pt）', updated_at=? "
                    "WHERE run_id=?", (_now(), run_id))
            elif state == "ERROR":
                conn.execute(
                    "UPDATE runs SET state='STOPPED', message='已停止（原异常任务终止）', updated_at=? "
                    "WHERE run_id=?", (_now(), run_id))
            else:
                conn.execute("ROLLBACK")
                raise ValueError(f"当前状态 {state} 不能停止")

        elif action == "resume":
            if state not in ("PAUSED", "ERROR"):
                conn.execute("ROLLBACK")
                raise ValueError(f"当前状态 {state} 不能继续")
            run_dir = RUNS_DIR / run_id
            if not (run_dir / "pause.pt").exists() and not (run_dir / "latest.pt").exists():
                conn.execute("ROLLBACK")
                raise ValueError("没有可用的完整断点（pause.pt/latest.pt）")
            pid = row["pid"]
            if pid and psutil.pid_exists(pid):
                # 训练进程在写完 PAUSED/ERROR 后可能还需一点时间退出，稍等它收尾
                try:
                    psutil.Process(pid).wait(timeout=5)
                except psutil.NoSuchProcess:
                    pass
                except psutil.TimeoutExpired:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"原训练进程仍在运行（pid={pid}），不能继续")
            conn.execute(
                "UPDATE runs SET state='RUNNING', message='恢复中', updated_at=? WHERE run_id=?",
                (_now(), run_id))
            spawn_resume = True

        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()

    if spawn_resume:
        try:
            pid = _spawn(run_id, resume=True)
        except Exception as exc:
            _update(run_id, state="ERROR", message=f"恢复训练进程失败: {exc}")
            raise
        _update(run_id, pid=pid, state="RUNNING", message="恢复中")
    return None


def status(run_id):
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"未知任务: {run_id}")
        state = row["state"]
        pid = row["pid"]
        if state in ("RUNNING", "PAUSING", "STOPPING") and pid:
            if not psutil.pid_exists(pid):
                # 训练进程可能在退出前刚写完终态，稍等再确认一次
                time.sleep(0.1)
                row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
                state = row["state"]
                pid = row["pid"]
                if state in ("RUNNING", "PAUSING", "STOPPING") and pid and not psutil.pid_exists(pid):
                    msg = "训练进程意外退出"
                    if (RUNS_DIR / run_id / "latest.pt").exists():
                        msg += "，存在最新完整断点，可继续恢复"
                    conn.execute(
                        "UPDATE runs SET state='ERROR', message=?, updated_at=? WHERE run_id=?",
                        (msg, _now(), run_id))
                    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return {
            "run_id": row["run_id"],
            "state": row["state"],
            "epoch": row["epoch"],
            "step": row["step"],
            "total_steps": row["total_steps"],
            "message": row["message"],
        }
    finally:
        conn.close()


def list_runs():
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT run_id FROM runs ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [r["run_id"] for r in rows]
    finally:
        conn.close()
