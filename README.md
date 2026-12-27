# 血细胞智能分类系统 · BloodMNIST

一个三人合作的医学图像分类课程项目。我们在 17,092 张细胞图上对比了三种卷积神经网络，并用 Streamlit 展示训练进度、八类预测概率和错分样本。仅供教学演示。

**[运行指南与完整源码](bloodmnist-classifier/) · [模型对比](bloodmnist-classifier/report/comparison.csv) · [逐类指标](bloodmnist-classifier/report/per_class.csv) · [M2 混淆矩阵](bloodmnist-classifier/runs/run_002/eval/confusion.png)**

## 模型有多确定，和它能否判对，是两个问题

在独立测试集上，M2 有 35 次把单核细胞识别成未成熟粒细胞。其中一次，模型对错误答案的置信度高达 99.7%。除了给低置信度样本加复核提示，我们还做了错分图库，让使用者按真实标签和预测标签回看原图。

下图为另一张验证集样本。选择 M2 并将复核阈值调至 80%，系统会对置信度为 75.14% 的预测提示人工复核。

<img src="bloodmnist-classifier/demo/screenshots/21_real_m2_80_review.png" width="720" alt="单图识别界面，显示血细胞图、八类概率及人工复核提示">

## 团队分工

| 成员 | 贡献 |
|---|---|
| A（我） | 方案设计、数据预处理、评估、误判分析与项目整合 |
| B | PyTorch 模型、训练控制、断点续训、预测与复测 |
| C | Streamlit 网页、交互设计、可视化与联调 |

图像来自 Yang 等的 [BloodMNIST](https://zenodo.org/records/10519652)，原图由 [Acevedo 等](https://doi.org/10.17632/snkd93bnjr.1) 提供，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。示例经过缩放并嵌入界面截图。

---

## Mash1ro06
Exercise: Introduction to GitHub
