"""B 组第一轮临时读取器：只读 shared/mini.npz，正式接入前使用。

正式接入后，train.py / predict.py 会改用 A 的 dataset.py，本文件保留仅作试跑。
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent


def load_preprocess():
    """读取 shared/example/preprocess.json（mini.npz 训练集统计量）。"""
    p = ROOT / "shared" / "example" / "preprocess.json"
    d = json.loads(p.read_text(encoding="utf-8-sig"))
    mean = np.asarray(d["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(d["std"], dtype=np.float32).reshape(3, 1, 1)
    return mean, std, d


class MiniDataset(Dataset):
    """shared/mini.npz: 16 张训练 + 8 张验证，[N,64,64,3] uint8，标签 [N,1]。"""

    def __init__(self, split="train"):
        d = np.load(ROOT / "shared" / "mini.npz")
        self.images = d[f"{split}_images"]
        self.labels = d[f"{split}_labels"]
        self.mean, self.std, self.preprocess = load_preprocess()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i].astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = (img - self.mean) / (self.std + 1e-8)
        x = torch.from_numpy(np.ascontiguousarray(img))
        y = torch.tensor(int(self.labels[i].reshape(-1)[0]), dtype=torch.long)
        return x, y
