# 血细胞图像分类 · BloodMNIST

用 PyTorch 训练三种卷积神经网络，用 Streamlit 逐张检查预测结果。输入是一张裁剪好的 64 × 64 RGB 细胞图，输出是八个类别的概率和预测类别。项目仅用于课程实验。

**团队分工**

| 成员 | 贡献 |
|---|---|
| A（仓库维护者） | 方案设计、数据预处理、评估与错分分析、项目整合 |
| B | 三个 CNN、训练控制、断点恢复、单图推理与复测 |
| C | Streamlit 交互、结果可视化、网页联调与验收 |

## 快速运行

在 Windows 上安装 64 位 Python 3.11，下载仓库并解压，在 `bloodmnist-classifier` 目录打开命令提示符。以下命令使用单独的虚拟环境。

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\activate.bat
python -m pip install -r requirements.txt
python check.py all
```

- **看界面**　运行 `start_mock.bat`，使用合成样图和模拟结果走通交互。模拟模式不代表模型实测表现。
- **试跑训练**　运行 `python train.py --smoke --model M1`，用随附的小样本检查训练流程。输出写入 `smoke_runs/`。
- **试用真实模型**　先执行 `python prepare_demo.py`，用三组已发布的配置和训练历史在本机登记已完成的实验。重复执行保留已有任务。再运行 `start_real.bat`，进入「单图识别」，选择 `run_002`，上传 `demo/acceptance_M2/val_M2.png`。预期结果为中性粒细胞，置信度约 75.14%。本步无需下载完整数据。
- **完整训练和错分图库**　下载 [BloodMNIST 64 × 64](https://zenodo.org/records/10519652/files/bloodmnist_64.npz?download=1)，保留原名，放到 `data/bloodmnist_64.npz`。运行 `python dataset.py --check` 核对数据和输入，再运行 `start_real.bat`。请在训练控制页新建任务，等待进度显示“已暂停”后再继续。停止会结束任务。
- **自动化测试**　运行 `python -m pip install -r requirements-dev.txt`。先用 `python prepare_demo.py` 登记任务，再用 `python -m pytest -q` 测试项目。

完整数据文件的 SHA-256 为 `4865e31d7fc4142e6f9a49c52b407b512dbe202e4ab7dd3915f824988e6cb0e6`。预处理参数在 `artifacts/preprocess.json`，`exchange/` 只用于检查接口。网页启动后请保留终端，关闭网页不会停止训练进程。

完整数据就绪后，`python evaluate.py --val-only` 可核对三组验证集结果。`python evaluate.py` 会重算测试结果并更新图表，建议在副本运行。仓库保留最佳权重 `best.pt`。每次新训练产生的断点、暂停记录和本机数据库不参与版本管理。

## 一张图如何触发人工复核

M2 把下图判为中性粒细胞，置信度为 75.14%。复核阈值从 70% 调到 80% 后，网页提示人工复核。调整阈值只改变提示，模型给出的八类概率保持不变。

<details open>
<summary>查看单图预测实测界面</summary>

<img src="demo/screenshots/21_real_m2_80_review.png" width="760" alt="M2 单图识别，预测中性粒细胞，复核阈值设为 80%">

</details>

## 哪些错误会被漏掉？

M2 在测试集上错分了 102 张，其中 35 张是把单核细胞认成了未成熟粒细胞。这 35 张里有一张的预测置信度达到 99.7%。只复核低置信度图片会漏掉它。于是我们在实验对比页提供了按真实类别和预测类别筛选错图的功能，供回看带标签的样本。

[查看 M2 混淆矩阵](runs/run_002/eval/confusion.png) · [八类 ROC 曲线](runs/run_002/eval/roc.png) · [逐类精确率、召回率和 F1](report/per_class.csv)

## 模型对比

沿用 BloodMNIST 官方划分。11,959 张训练图用于拟合，1,712 张验证图用于选择权重和模型，3,421 张测试图用于最终评估。各模型在 CPU 上训练 30 轮，每批 64 张，使用普通交叉熵。每组配置只训练一次。

| 模型 | 结构 | 参数量 | 验证集宏平均 F1 | 测试准确率 | 测试集宏平均 F1 |
|---|---|---:|---:|---:|---:|
| M1 | 两层卷积 | 2,117,704 | 0.9704 | 96.76% | 0.9655 |
| M2 | 三层卷积、批归一化、Dropout | 4,292,616 | **0.9781** | 97.02% | 0.9691 |
| M3 | 五层卷积、残差连接、全局平均池化 | 571,144 | 0.9758 | **97.34%** | **0.9704** |

数据见[三组实测记录](report/comparison.csv)。每个模型先保留验证损失最低的权重，再按验证集宏平均 F1 推荐 M2。M3 在独立测试集上多判对了 11 张。单次实验无法判断这个差距能否稳定复现。

## 项目中的 Python 接口

| 模块 | 调用 | 用途 |
|---|---|---|
| dataset | `get_dataset(split, model_id)` | 按官方划分读取数据，仅训练集随机增强 |
| dataset | `preprocess_image(image, model_id)` | 上传图片复用验证阶段的预处理，只使用训练集统计量 |
| predict | `predict_one(image, checkpoint_path)` | 返回类别编号、类别名、八类概率和置信度 |
| control | `start(config)`、`send(run_id, action)` | 新建训练任务，提交暂停、继续和停止请求 |
| control | `status(run_id)`、`list_runs()` | 查询任务状态与训练进度 |

以上接口由本机程序调用。本项目未提供公网 HTTP 接口。训练和评估均在本机进行。

## 数据来源

- 数据集由 Yang 等整理，见 [MedMNIST v2 / BloodMNIST](https://zenodo.org/records/10519652)。
- 原始血细胞图像来自 [Acevedo 等，2020](https://doi.org/10.17632/snkd93bnjr.1)。界面展示的是 BloodMNIST 验证集第 693 号样本（从 0 计数），已缩放并嵌入网页截图。项目中的真实样图和联调小样本取自同一数据集，模拟样例另见 `demo/samples/`。图像许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

