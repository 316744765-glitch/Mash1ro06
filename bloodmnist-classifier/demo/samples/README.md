# 演示样图（模拟）

本目录所有 PNG 都是 **模拟后端生成的合成图**，不是真实 BloodMNIST/原始血细胞图像，不得放进实验报告当成真实样本。

- `[0-9][0-9]_*.png`：可上传的 64×64 合成小图；`manifest.csv` 记录模拟预测与置信度。
- `near_threshold_eosinophil...png`：confidence≈0.70，可把复核阈值拖到 0.70（等于不提示）或 0.71（低于阈值，提示人工复核）。
- `bad_decoding_demo.png`：故意损坏的文件，仅用于检查“坏图提示重选、不调用模型”。
- 重新生成：在 `blood-cell/` 下执行 `python tools/build_demo_samples.py`。
