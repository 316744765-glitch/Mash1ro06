"""组员 B：单图预测。

用法：
    python predict.py
    python predict.py --image shared/probe.png --checkpoint smoke_runs/smoke_M1/best.pt --out exchange/prediction.json

接口（任务书第 5 页）：
    predict_one(image, checkpoint_path) -> {"class_id", "label", "probs", "confidence"}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from models import build_model

ROOT = Path(__file__).resolve().parent


def _preprocess(image, preprocess):
    """与训练一致：转 RGB、等比例(当前仅 64x64)缩放、/255、按训练集 mean/std 归一化。"""
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = ImageOps.exif_transpose(image)
    if image.size != (64, 64):
        image = image.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0          # [64,64,3]
    arr = np.transpose(arr, (2, 0, 1))                         # [3,64,64]
    mean = np.asarray(preprocess["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(preprocess["std"], dtype=np.float32).reshape(3, 1, 1)
    arr = (arr - mean) / (std + 1e-8)
    return torch.from_numpy(np.ascontiguousarray(arr))


def predict_one(image: Image.Image, checkpoint_path) -> dict:
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    config = ckpt["config"]
    preprocess = ckpt.get("preprocess") or {}

    model = build_model(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if config.get("data_source") == "real":
        # 正式接入后复用 A 的预处理函数，保证与训练/评估一致
        import dataset
        x = dataset.preprocess_image(image, config["model_id"])
    else:
        x = _preprocess(image, preprocess)
    if x.dim() == 3:
        x = x.unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].cpu().tolist()

    class_id = int(max(range(len(probs)), key=probs.__getitem__))
    labels = preprocess.get("class_names") or json.loads(
        (ROOT / "shared" / "labels.json").read_text(encoding="utf-8-sig"))
    return {
        "class_id": class_id,
        "label": labels[class_id],
        "probs": [float(p) for p in probs],
        "confidence": float(probs[class_id]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "shared" / "probe.png"))
    ap.add_argument("--checkpoint", default=str(ROOT / "runs" / "run_002" / "best.pt"))
    ap.add_argument("--out", default=str(ROOT / "exchange" / "prediction.json"))
    args = ap.parse_args()

    image = Image.open(args.image)
    result = predict_one(image, args.checkpoint)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"已写入: {out}")


if __name__ == "__main__":
    main()
