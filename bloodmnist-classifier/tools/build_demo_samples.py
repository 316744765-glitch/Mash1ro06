"""为模拟版演示生成一组可上传的合成 PNG（不是真实 BloodMNIST 图像）。

用法（在 blood-cell 目录）：
    python tools/build_demo_samples.py

只读 mock_store 中 demo_M1 的模拟 predictions.csv，不触碰真实 runs 或数据集。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from ui.contract import CLASS_NAMES, CLASS_NAMES_EN  # noqa: E402
from ui.mock_backend import MockBackend  # noqa: E402


def main() -> None:
    backend = MockBackend(ROOT / "mock_store")
    samples_dir = ROOT / "demo" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    frame = backend.get_predictions("demo_M1").copy()
    prob_columns = [f"p{i}" for i in range(8)]
    frame["confidence"] = frame[prob_columns].max(axis=1)
    frame["correct"] = frame["y_true"] == frame["y_pred"]

    picked: list[tuple[str, int, str]] = []
    # 八类各选一张高置信且分类正确的模拟样图，便于看固定类别顺序。
    for class_id in range(8):
        rows = frame[frame["correct"] & (frame["y_true"] == class_id)].sort_values(
            "confidence", ascending=False
        )
        if not rows.empty:
            english = CLASS_NAMES_EN[class_id].lower().replace(" ", "_")
            picked.append((f"class{class_id}_{english}_confident", int(rows.iloc[0]["index"]), "correct_high_conf"))
    # 一张 confidence≈0.70 的图：把阈值拖到 0.70 可触发“等于不提示 / 略高于不提示”；拖到 0.71 会提示。
    near = frame[frame["correct"] & frame["confidence"].between(0.69, 0.70)]
    if not near.empty:
        row = near.sort_values("confidence", ascending=False).iloc[0]
        picked.append(("near_threshold_eosinophil", int(row["index"]), "correct_near_threshold"))
    # 一张模拟错分图，可用于演示“错分图库”和“错分不等于概率最高就一定对”。
    wrong = frame[~frame["correct"]].sort_values("confidence", ascending=False)
    if not wrong.empty:
        picked.append(("mock_misclassified", int(wrong.iloc[0]["index"]), "wrong_high_conf"))

    manifest: list[dict[str, object]] = []
    for number, (name, index, note) in enumerate(picked, start=1):
        row = frame.loc[frame["index"] == index].iloc[0]
        filename = f"{number:02d}_{name}.png"
        image = backend.test_image(index).convert("RGB")
        image.save(samples_dir / filename)
        manifest.append(
            {
                "file": filename,
                "mock_test_index": index,
                "true_class": CLASS_NAMES[int(row["y_true"])],
                "predicted_class": CLASS_NAMES[int(row["y_pred"])],
                "confidence": round(float(row["confidence"]), 6),
                "note": note,
                "source": "synthetic_mock_not_bloodmnist",
            }
        )
    (samples_dir / "manifest.csv").write_text(
        pd.DataFrame(manifest).to_csv(index=False), encoding="utf-8-sig"
    )
    # 一个扩展名正确、内容不是图片的坏文件，用来验证页面“解码失败不调用 predict”的分支。
    (samples_dir / "bad_decoding_demo.png").write_bytes(
        b"NOT_A_PNG: this file is only for testing the decode error path.\n"
    )
    (samples_dir / "README.md").write_text(
        "# 演示样图（模拟）\n\n"
        "本目录所有 PNG 都是 **模拟后端生成的合成图**，不是真实 BloodMNIST/原始血细胞图像，"
        "不得放进实验报告当成真实样本。\n\n"
        "- `[0-9][0-9]_*.png`：可上传的 64×64 合成小图；`manifest.csv` 记录模拟预测与置信度。\n"
        "- `near_threshold_eosinophil...png`：confidence≈0.70，可把复核阈值拖到 0.70（等于不提示）"
        "或 0.71（低于阈值，提示人工复核）。\n"
        "- `bad_decoding_demo.png`：故意损坏的文件，仅用于检查“坏图提示重选、不调用模型”。\n"
        "- 重新生成：在 `blood-cell/` 下执行 `python tools/build_demo_samples.py`。\n",
        encoding="utf-8",
    )
    print(f"written {len(picked)} sample images + manifest + bad file to {samples_dir}")


if __name__ == "__main__":
    main()
