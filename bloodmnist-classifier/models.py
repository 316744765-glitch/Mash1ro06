"""组员 B：模型定义与配置校验（第一轮先实现 M1–M3）。"""
import torch
import torch.nn as nn

MODEL_DEFAULTS = {
    "M1": {"lr": 0.001,  "optimizer": "Adam",  "activation": "ReLU", "batch_size": 64},
    "M2": {"lr": 0.001,  "optimizer": "Adam",  "activation": "ReLU", "batch_size": 64},
    "M3": {"lr": 0.0005, "optimizer": "AdamW", "activation": "GELU", "batch_size": 64},
}


def _act(name):
    if name == "ReLU":
        return nn.ReLU()
    if name == "GELU":
        return nn.GELU()
    raise ValueError(f"不支持的激活函数: {name}")


def normalize_config(cfg):
    """补默认值，不修改传入的 dict。"""
    cfg = dict(cfg)
    cfg.setdefault("epochs", 30)
    cfg.setdefault("seed", 42)
    return cfg


def validate_config(cfg):
    required = ["model_id", "lr", "optimizer", "activation",
                "batch_size", "epochs", "seed"]
    for k in required:
        if k not in cfg:
            raise ValueError(f"配置缺少必填字段: {k}")
    if cfg["model_id"] == "M4":
        raise ValueError("M4 为选做，当前版本未实现")
    if cfg["model_id"] not in MODEL_DEFAULTS:
        raise ValueError(f"未知模型编号: {cfg['model_id']}")
    if not isinstance(cfg["lr"], (int, float)) or cfg["lr"] <= 0:
        raise ValueError("lr 必须大于 0")
    if cfg["optimizer"] not in ("Adam", "AdamW"):
        raise ValueError("optimizer 只能是 Adam 或 AdamW")
    if cfg["activation"] not in ("ReLU", "GELU"):
        raise ValueError("activation 只能是 ReLU 或 GELU")
    for k in ("batch_size", "epochs"):
        if not isinstance(cfg[k], int) or cfg[k] <= 0:
            raise ValueError(f"{k} 必须是正整数")
    if not isinstance(cfg["seed"], int):
        raise ValueError("seed 必须是整数")
    return cfg


def make_optimizer(model, config):
    if config["optimizer"] == "Adam":
        return torch.optim.Adam(model.parameters(), lr=config["lr"])
    if config["optimizer"] == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=config["lr"])
    raise ValueError(f"不支持的优化器: {config['optimizer']}")


class M1(nn.Module):
    """两层卷积 32、64；输入 [N,3,64,64]，输出 [N,8] 原始分数。"""

    def __init__(self, activation="ReLU"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), _act(activation), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), _act(activation), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128), _act(activation),
            nn.Linear(128, 8),
        )

    def forward(self, x):
        return self.net(x)


class M2(nn.Module):
    """三层卷积 32/64/128 + BatchNorm + Dropout 0.3。"""

    def __init__(self, activation="ReLU"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), _act(activation), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), _act(activation), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), _act(activation), nn.MaxPool2d(2),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512), _act(activation), nn.Dropout(0.3),
            nn.Linear(512, 8),
        )

    def forward(self, x):
        return self.net(x)


class M3(nn.Module):
    """五层卷积 32/64/128/128/256，128 通道处加残差。"""

    def __init__(self, activation="GELU"):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), _act(activation), nn.MaxPool2d(2))
        self.b1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), _act(activation), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), _act(activation))
        self.res = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128))
        self.add_act = _act(activation)
        self.pool = nn.MaxPool2d(2)
        self.b4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), _act(activation), nn.MaxPool2d(2))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), _act(activation), nn.Linear(128, 8))

    def forward(self, x):
        x = self.b2(self.b1(self.stem(x)))
        x = self.add_act(self.res(x) + x)
        x = self.pool(x)
        x = self.b4(x)
        return self.head(x)


def build_model(config):
    """按配置构建八分类网络（M1–M3）。"""
    cfg = normalize_config(config)
    validate_config(cfg)
    mid = cfg["model_id"]
    if mid == "M1":
        return M1(cfg["activation"])
    if mid == "M2":
        return M2(cfg["activation"])
    if mid == "M3":
        return M3(cfg["activation"])
    if mid == "M4":
        raise ValueError("M4 为选做，当前版本未实现")
    raise ValueError(f"未知模型: {mid}")
