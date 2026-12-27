"""BloodMNIST 64×64 · A 的数据接口。B、C 直接 import，无需运行旧 Notebook。"""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bloodmnist_64.npz"
ART = ROOT / "artifacts"
COUNTS = {"train": 11959, "val": 1712, "test": 3421}
MODELS = ("M1", "M2", "M3", "M4")
CLASS_NAMES = ["嗜碱性粒细胞", "嗜酸性粒细胞", "幼红细胞", "未成熟粒细胞",
               "淋巴细胞", "单核细胞", "中性粒细胞", "血小板"]

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def load_split(split):
    """原始图像为 uint8 NHWC，标签展平，保持官方顺序。"""
    if split not in COUNTS:
        raise ValueError("split 取 train、val 或 test")
    if not DATA.is_file():
        raise FileNotFoundError(f"请放入官方数据文件 {DATA}")
    with np.load(DATA, allow_pickle=False) as data:
        x = data[f"{split}_images"]
        y = data[f"{split}_labels"].reshape(-1)
    if (x.shape != (COUNTS[split],64,64,3) or x.dtype != np.uint8 or
        y.shape != (len(x),) or y.dtype.kind not in "iu" or
        not np.array_equal(np.unique(y),np.arange(8))):
        raise ValueError(f"{split} 的尺寸、标签或类型异常，请检查原始文件")
    return x, y

def _validate(p):
    if p["class_names"] != CLASS_NAMES or p["version"] != "2.0":
        raise ValueError("预处理版本或标签顺序不符")
    v = np.array([p["mean"],p["std"]], dtype=float)
    if v.shape != (2,3) or not np.isfinite(v).all() or (v[1] <= 0).any():
        raise ValueError("RGB 统计量错误")
    return p

def prepare_params():
    """只从原始训练集计算。按通道分批累加，避免把全库转为浮点图像。"""
    global params
    images, y = load_split("train")
    counts = np.bincount(y, minlength=8)
    sums, squares = np.zeros(3), np.zeros(3)
    for start in range(0,len(y),256):
        chunk = images[start:start+256].reshape(-1,3).astype(np.float64)
        sums += chunk.sum(0)
        squares += (chunk*chunk).sum(0)
    n = images.size // 3
    mean = sums/n
    std = np.sqrt(squares/n - mean**2)
    params = _validate(dict(version="2.0",class_names=CLASS_NAMES,
                            mean=(mean/255).tolist(),std=(std/255).tolist()))
    weights = (len(y)/(8*counts)).tolist()
    ART.mkdir(exist_ok=True)
    for name,d in [("preprocess",params),("class_weights",weights)]:
        (ART/f"{name}.json").write_text(json.dumps(d,ensure_ascii=False,indent=4),encoding="utf-8")
    return params, weights

params = _validate(read_json(ART/"preprocess.json")) if (ART/"preprocess.json").is_file() else None

def class_weights(device="cpu"):
    """给训练用 CrossEntropyLoss，可选。普通对照组及验证损失不加权。"""
    weights = torch.tensor(read_json(ART/"class_weights.json"),dtype=torch.float32)
    if weights.shape != (8,) or not torch.isfinite(weights).all() or weights.min() <= 0:
        raise ValueError("类别权重异常")
    return weights.to(device)

def _as_image(x):
    if isinstance(x,Image.Image):
        return ImageOps.exif_transpose(x).convert("RGB")
    return Image.fromarray(x).convert("RGB")

def make_transform(model_id, train=False):
    """同一张 64×64 图的验证、测试、上传共用这一套确定性变换。"""
    if model_id not in MODELS:
        raise ValueError(f"不支持的模型 {model_id}")
    if params is None:
        raise FileNotFoundError("先运行 python dataset.py --check")
    steps = [_as_image]
    if train:
        steps.extend([T.RandomHorizontalFlip(0.5), T.Pad(12,padding_mode="reflect"),
                      T.RandomRotation(15,interpolation=T.InterpolationMode.BILINEAR),
                      T.CenterCrop(64)])
    if model_id == "M4":
        # 选做 ResNet18 IMAGENET1K_V1，复用其官方预处理，不下载权重。
        from torchvision.models import ResNet18_Weights
        steps.append(ResNet18_Weights.IMAGENET1K_V1.transforms())
    else:
        steps.extend([T.ToTensor(),T.Normalize(params["mean"],params["std"])])
    return T.Compose(steps)

class BloodDataset(Dataset):
    def __init__(self, split, transform):
        self.images, self.labels = load_split(split)
        self.transform = transform
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        x = self.transform(self.images[i])
        return x, torch.tensor(self.labels[i], dtype=torch.long)

def get_dataset(split, model_id):
    return BloodDataset(split, make_transform(model_id, train=(split=="train")))

def preprocess_image(image, model_id):
    """传入已裁好的单细胞 PIL 图片，输出 CHW。B 在模型前调用 unsqueeze(0)。"""
    if not isinstance(image,Image.Image):
        raise TypeError("请传入 PIL.Image.Image")
    transform = make_transform(model_id)
    rgb = _as_image(image)
    if rgb.size != (64,64):
        color = tuple(round(v*255) for v in params["mean"])
        rgb = ImageOps.pad(rgb,(64,64),method=Image.Resampling.BILINEAR,color=color)
    return transform(rgb)

def get_loader(split, model_id, batch_size=64, seed=42):
    """便捷检查用。正式断点续训的采样顺序、进度与随机状态由 B 管理。"""
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(get_dataset(split,model_id),batch_size=batch_size,
                      shuffle=split=="train",generator=gen,num_workers=0,drop_last=False)

def check_interfaces():
    import io
    lines = []
    for split in COUNTS:
        loader=get_loader(split,"M1")
        ds=loader.dataset
        x,y=next(iter(loader))
        if (x.shape!=(64,3,64,64) or y.shape!=(64,) or x.dtype!=torch.float32 or
            y.dtype!=torch.int64 or not torch.isfinite(x).all()):
            raise ValueError(f"{split} 批次检查失败")
        lines.append(f"{split}: {len(ds)} 张，首批 {list(x.shape)}，标签 {list(y.shape)}")
        if split=="val":
            for name in MODELS:
                ds.transform=make_transform(name)
                size=224 if name=="M4" else 64
                for i in [int(np.flatnonzero(ds.labels==k)[0]) for k in range(8)]:
                    buf=io.BytesIO()
                    Image.fromarray(ds.images[i]).save(buf,format="PNG")
                    buf.seek(0)
                    with Image.open(buf) as im:
                        one=preprocess_image(im,name)
                    if one.shape!=(3,size,size) or not torch.equal(one,ds[i][0]):
                        raise ValueError(f"{name} 验证和上传路径不一致")
                lines.append(f"{name}：8 张 PNG 单图与验证输入逐元素一致，尺寸 {size}×{size}")
    return lines

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true",help="重算参数并检查接口")
    if ap.parse_args().check:
        prepare_params()
        print(*check_interfaces(),sep="\n")
    else:
        ap.print_help()

