"""组员 B：训练入口。

用法：
    python train.py --smoke --model M1            # 第一轮最小试跑（mini.npz，2 轮）
    # 正式训练由 control.start(config) 创建 run 后自动调用：
    python train.py --run-id run_001 [--resume]

正式训练要点：
    - 每轮更新 latest.pt；验证损失严格降低才更新 best.pt；
    - 每批参数更新后检查控制指令；暂停写 pause.pt，停止写 latest.pt；
    - --resume 时从 pause.pt/latest.pt 中步数最新的完整断点恢复。
"""
import argparse
import csv
import json
import math
import random
import sqlite3
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from b_mini_data import MiniDataset
from models import build_model, make_optimizer, normalize_config, validate_config

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
CONTROL_DB = RUNS_DIR / "control.db"


# ---------------------------------------------------------------------------
# 数据来源：先 mini.npz；A 的 dataset.py + artifacts/preprocess.json 就绪后自动用真实数据
# ---------------------------------------------------------------------------
def dataset_available():
    try:
        import dataset
        return (
            callable(getattr(dataset, "get_dataset", None))
            and callable(getattr(dataset, "preprocess_image", None))
            and (ROOT / "artifacts" / "preprocess.json").exists()
        )
    except Exception:
        return False


def resolve_data_source():
    return "real" if dataset_available() else "mini"


def load_preprocess_for_source(source):
    path = ROOT / ("artifacts/preprocess.json" if source == "real"
                   else "shared/example/preprocess.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dataset_size(source, model_id):
    if source == "real":
        import dataset
        return len(dataset.get_dataset("train", model_id))
    d = np.load(ROOT / "shared" / "mini.npz")
    return len(d["train_labels"])


def build_datasets(config, smoke=False):
    source = "mini" if smoke else config.get("data_source", "mini")
    if source == "real":
        import dataset
        train_ds = dataset.get_dataset("train", config["model_id"])
        val_ds = dataset.get_dataset("val", config["model_id"])
        preprocess = config.get("preprocess") or load_preprocess_for_source("real")
    else:
        train_ds = MiniDataset("train")
        val_ds = MiniDataset("val")
        preprocess = train_ds.preprocess
    return train_ds, val_ds, preprocess, source


# ---------------------------------------------------------------------------
# 控制数据库（正式训练时与 control.py 共用 runs/control.db）
# ---------------------------------------------------------------------------
def _db():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CONTROL_DB, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def update_run(run_id, **fields):
    if not fields:
        return
    fields["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cols = ", ".join(f"{k}=?" for k in fields)
    conn = _db()
    try:
        conn.execute(f"UPDATE runs SET {cols} WHERE run_id=?",
                     (*fields.values(), run_id))
        conn.commit()
    finally:
        conn.close()


def poll_command(run_id):
    conn = _db()
    try:
        row = conn.execute(
            "SELECT id, action FROM commands WHERE run_id=? AND consumed=0 ORDER BY id LIMIT 1",
            (run_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute("UPDATE commands SET consumed=1 WHERE id=?", (row[0],))
        conn.commit()
        return row[1]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state():
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def macro_f1(y_true, y_pred, n_classes=8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        if tp == 0:
            f1s.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1s.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1s))


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total, correct = 0.0, 0, 0
    ys, preds = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        ys.extend(y.cpu().tolist())
        preds.extend(pred.cpu().tolist())
    return total_loss / max(total, 1), correct / max(total, 1), macro_f1(ys, preds)


def append_history(path, row):
    """追加一行；同一 epoch 已存在则跳过，避免恢复后重复写日志。"""
    epochs = set()
    has_header = path.exists() and path.stat().st_size > 0
    if has_header:
        with path.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    epochs.add(int(r["epoch"]))
                except Exception:
                    pass
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not has_header:
            writer.writerow(["epoch", "train_loss", "val_loss", "train_acc",
                             "val_acc", "val_macro_f1", "seconds"])
        if row[0] not in epochs:
            writer.writerow(row)


def build_ckpt(model, optimizer, config, preprocess, completed_epochs,
               batch_in_epoch, order, global_step, best_val_loss, partial,
               last_logged_epoch):
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "preprocess": preprocess,
        "completed_epochs": completed_epochs,
        "batch_in_epoch": batch_in_epoch,
        "epoch": completed_epochs + (1 if batch_in_epoch > 0 else 0),
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "epoch_train_loss_sum": partial["loss_sum"],
        "epoch_train_correct": partial["correct"],
        "epoch_train_total": partial["total"],
        "epoch_train_seconds": partial["seconds"],
        "order": order,
        "last_logged_epoch": last_logged_epoch,
        "rng_state": get_rng_state(),
    }


# ---------------------------------------------------------------------------
# 第一轮试跑
# ---------------------------------------------------------------------------
def run_smoke(args):
    cfg_path = Path(args.config) if args.config else ROOT / "shared" / "example" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    cfg["model_id"] = args.model
    cfg = normalize_config(cfg)
    cfg["epochs"] = 2
    validate_config(cfg)

    out_dir = Path(args.out) if args.out else ROOT / "smoke_runs" / f"smoke_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])
    device = torch.device("cpu")
    train_ds, val_ds, preprocess, _ = build_datasets(cfg, smoke=True)
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, cfg)

    (out_dir / "config.json").write_text(
        json.dumps({**cfg, "device": str(device), "data_source": "mini",
                    "preprocess": preprocess,
                    "preprocess_version": preprocess.get("version")},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    history_path = out_dir / "history.csv"
    history_path.write_text("epoch,train_loss,val_loss,train_acc,val_acc,val_macro_f1,seconds\n",
                            encoding="utf-8")

    best_val = float("inf")
    print(f"[smoke] model={cfg['model_id']} device={device} "
          f"train={len(train_ds)} val={len(val_ds)}", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        running_loss, total, correct = 0.0, 0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            if epoch == 1 and step == 1:
                print(f"[smoke] logits.shape={tuple(logits.shape)} (应为 [N,8])", flush=True)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        seconds = time.time() - t0
        append_history(history_path, [epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                      f"{train_acc:.6f}", f"{val_acc:.6f}",
                                      f"{val_f1:.6f}", f"{seconds:.3f}"])
        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "preprocess": preprocess,
            "epoch": epoch,
            "val_loss": val_loss,
        }
        atomic_save(ckpt, out_dir / "latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            atomic_save(ckpt, out_dir / "best.pt")
        print(f"[smoke] epoch {epoch}/{cfg['epochs']} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f}", flush=True)
    print(f"[smoke] 完成，权重: {out_dir / 'best.pt'}", flush=True)


# ---------------------------------------------------------------------------
# 正式训练
# ---------------------------------------------------------------------------
def _load_resume_checkpoint(run_dir):
    candidates = []
    for name in ("pause.pt", "latest.pt"):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if isinstance(ckpt, dict) and "model_state" in ckpt and "optimizer_state" in ckpt:
            candidates.append(ckpt)
    if not candidates:
        raise RuntimeError("没有可用的完整断点（pause.pt/latest.pt）")
    return max(candidates, key=lambda c: int(c.get("global_step", 0)))


def train_formal(run_id, resume=False):
    run_dir = RUNS_DIR / run_id
    config = normalize_config(
        json.loads((run_dir / "config.json").read_text(encoding="utf-8-sig")))
    validate_config(config)

    train_ds, val_ds, preprocess, source = build_datasets(config, smoke=False)
    config["data_source"] = source
    bs = config["batch_size"]
    n_train = len(train_ds)
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = config["epochs"] * steps_per_epoch
    device = torch.device(config.get("device") or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[train] data_source={source} train={n_train} val={len(val_ds)} "
          f"batch={bs} epochs={config['epochs']} device={device}", flush=True)
    set_seed(config["seed"])

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    completed_epochs = 0
    start_pos = 0
    global_step = 0
    best_val = float("inf")
    last_logged = 0
    order = None
    partial = {"loss_sum": 0.0, "correct": 0, "total": 0, "seconds": 0.0}

    if resume:
        ckpt = _load_resume_checkpoint(run_dir)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        completed_epochs = int(ckpt.get("completed_epochs", 0))
        start_pos = int(ckpt.get("batch_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        last_logged = int(ckpt.get("last_logged_epoch", completed_epochs))
        order = ckpt.get("order")
        partial = {
            "loss_sum": float(ckpt.get("epoch_train_loss_sum", 0.0)),
            "correct": int(ckpt.get("epoch_train_correct", 0)),
            "total": int(ckpt.get("epoch_train_total", 0)),
            "seconds": float(ckpt.get("epoch_train_seconds", 0.0)),
        }
        if "rng_state" in ckpt:
            set_rng_state(ckpt["rng_state"])
        if start_pos > 0 and (not isinstance(order, list) or len(order) != n_train):
            raise RuntimeError("断点里缺少有效的采样顺序 order，无法从轮中恢复")
        print(f"[train] resume from step={global_step} "
              f"completed_epochs={completed_epochs} batch_in_epoch={start_pos}", flush=True)

    update_run(run_id, epoch=completed_epochs + 1, step=global_step,
               total_steps=total_steps, message="训练中")

    history_path = run_dir / "history.csv"
    start_epoch = completed_epochs + 1
    if start_epoch > config["epochs"]:
        update_run(run_id, state="DONE", epoch=config["epochs"],
                   step=global_step, message=f"已完成（步数 {global_step}）")
        return

    epoch = start_epoch
    pos = start_pos  # 当前轮已完成的批次数
    while epoch <= config["epochs"]:
        if pos == 0:
            order = torch.randperm(n_train).tolist()
            partial = {"loss_sum": 0.0, "correct": 0, "total": 0, "seconds": 0.0}
        elif not isinstance(order, list) or len(order) != n_train:
            raise RuntimeError("采样顺序 order 无效，无法继续训练")

        remaining = order[pos * bs:]
        # 轮中恢复时重建迭代器，避免再次消耗训练用的全局随机数。
        # 训练从轮首开始时保留原行为。仅用于当前 num_workers=0 的加载器。
        resume_gen = torch.Generator().manual_seed(config["seed"]) if pos > 0 else None
        loader = DataLoader(train_ds, batch_size=bs, sampler=remaining,
                            num_workers=0, generator=resume_gen)
        model.train()
        t0 = time.time()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            if epoch == 1 and pos == 0 and partial["total"] == 0 and global_step == 0:
                print(f"[train] logits.shape={tuple(logits.shape)} (应为 [N,8])", flush=True)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            pos += 1
            global_step += 1
            partial["loss_sum"] += loss.item() * y.size(0)
            partial["correct"] += (logits.argmax(1) == y).sum().item()
            partial["total"] += y.size(0)
            update_run(run_id, epoch=epoch, step=global_step)

            if pos < steps_per_epoch:
                cmd = poll_command(run_id)
                if cmd == "pause":
                    partial["seconds"] += time.time() - t0
                    ckpt = build_ckpt(model, optimizer, config, preprocess,
                                      completed_epochs=epoch - 1, batch_in_epoch=pos,
                                      order=order, global_step=global_step,
                                      best_val_loss=best_val, partial=partial,
                                      last_logged_epoch=last_logged)
                    atomic_save(ckpt, run_dir / "pause.pt")
                    update_run(run_id, state="PAUSED", epoch=epoch, step=global_step,
                               message=f"已暂停（下一批 {pos}/{steps_per_epoch}，步数 {global_step}）")
                    print(f"[train] paused at step={global_step} pos={pos}", flush=True)
                    return
                if cmd == "stop":
                    partial["seconds"] += time.time() - t0
                    ckpt = build_ckpt(model, optimizer, config, preprocess,
                                      completed_epochs=epoch - 1, batch_in_epoch=pos,
                                      order=order, global_step=global_step,
                                      best_val_loss=best_val, partial=partial,
                                      last_logged_epoch=last_logged)
                    atomic_save(ckpt, run_dir / "latest.pt")
                    update_run(run_id, state="STOPPED", epoch=epoch, step=global_step,
                               message=f"已停止（步数 {global_step}）")
                    print(f"[train] stopped at step={global_step}", flush=True)
                    return

        seconds = partial["seconds"] + (time.time() - t0)
        train_loss = partial["loss_sum"] / max(partial["total"], 1)
        train_acc = partial["correct"] / max(partial["total"], 1)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)

        append_history(history_path, [
            epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
            f"{train_acc:.6f}", f"{val_acc:.6f}", f"{val_f1:.6f}", f"{seconds:.3f}",
        ])

        completed_epochs = epoch
        partial_reset = {"loss_sum": 0.0, "correct": 0, "total": 0, "seconds": 0.0}
        if val_loss < best_val:          # 严格降低才更新
            best_val = val_loss
            atomic_save({
                "model_state": model.state_dict(),
                "config": config,
                "preprocess": preprocess,
                "epoch": epoch,
                "val_loss": val_loss,
            }, run_dir / "best.pt")

        latest = build_ckpt(model, optimizer, config, preprocess,
                            completed_epochs=epoch, batch_in_epoch=0, order=None,
                            global_step=global_step, best_val_loss=best_val,
                            partial=partial_reset, last_logged_epoch=epoch)
        atomic_save(latest, run_dir / "latest.pt")
        last_logged = epoch
        update_run(run_id, epoch=epoch, step=global_step,
                   message=f"训练中（第 {epoch}/{config['epochs']} 轮完成）")
        print(f"[train] epoch {epoch}/{config['epochs']} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} best={best_val:.4f}", flush=True)

        if epoch >= config["epochs"]:
            update_run(run_id, state="DONE", epoch=config["epochs"], step=global_step,
                       message=f"已完成（{config['epochs']} 轮，步数 {global_step}）")
            print(f"[train] done at step={global_step}", flush=True)
            return

        cmd = poll_command(run_id)
        if cmd == "pause":
            ckpt = build_ckpt(model, optimizer, config, preprocess,
                              completed_epochs=epoch, batch_in_epoch=0, order=None,
                              global_step=global_step, best_val_loss=best_val,
                              partial=partial_reset, last_logged_epoch=epoch)
            atomic_save(ckpt, run_dir / "pause.pt")
            update_run(run_id, state="PAUSED", epoch=epoch, step=global_step,
                       message=f"已暂停（第 {epoch} 轮结束，步数 {global_step}）")
            print(f"[train] paused at epoch boundary step={global_step}", flush=True)
            return
        if cmd == "stop":
            update_run(run_id, state="STOPPED", epoch=epoch, step=global_step,
                       message=f"已停止（步数 {global_step}）")
            print(f"[train] stopped at epoch boundary step={global_step}", flush=True)
            return

        epoch += 1
        pos = 0
        order = None
        partial = partial_reset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="用 shared/mini.npz 少量样本试跑")
    ap.add_argument("--model", default="M1", choices=["M1", "M2", "M3", "M4"])
    ap.add_argument("--config", default=None, help="试跑配置，默认 shared/example/config.json")
    ap.add_argument("--out", default=None, help="试跑输出目录")
    ap.add_argument("--run-id", default=None, help="正式训练的 run_id（由 control.start 创建）")
    ap.add_argument("--resume", action="store_true", help="从 pause.pt/latest.pt 恢复")
    args = ap.parse_args()

    if args.smoke:
        run_smoke(args)
        return

    if not args.run_id:
        raise SystemExit("请使用 --smoke 试跑，或通过 control.start(config) 启动正式训练")

    try:
        train_formal(args.run_id, resume=args.resume)
    except Exception as exc:
        traceback.print_exc()
        try:
            update_run(args.run_id, state="ERROR", message=f"训练异常: {exc}")
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
