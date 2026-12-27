"""Register the three published experiments without sharing a local SQLite DB."""
import csv
import json
from contextlib import closing
from pathlib import Path

import control


def main():
    root = Path(__file__).resolve().parent / "runs"
    rows = []
    for i in (1, 2, 3):
        run_id = f"run_{i:03}"
        path = root / run_id
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
        with (path / "history.csv").open(encoding="utf-8-sig", newline="") as f:
            history = list(csv.DictReader(f))
        epochs = int(cfg["epochs"])
        steps = epochs * int(cfg["steps_per_epoch"])
        if (cfg["model_id"] != f"M{i}" or steps != cfg["total_steps"]
                or [int(r["epoch"]) for r in history] != list(range(1, epochs + 1))
                or not (path / "best.pt").is_file()
                or not (path / "eval/metrics.json").is_file()):
            raise ValueError(f"Missing or inconsistent experiment files: {run_id}")
        rows.append((run_id, epochs, steps, steps, f"已完成（{epochs} 轮，步数 {steps}）"))

    with closing(control._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.executemany(
            """INSERT OR IGNORE INTO runs
               (run_id, state, epoch, step, total_steps, message, created_at, updated_at)
               VALUES (?, 'DONE', ?, ?, ?, ?, NULL, NULL)""", rows
        )
    print("Registered published experiments. Existing local runs unchanged.")


if __name__ == "__main__":
    main()
