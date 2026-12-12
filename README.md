# 猫狗照片分类

这是一个可以自己训练、选图预测的猫狗分类器。最初的版本把每张照片缩放到 100 × 100，将 30,000 个 RGB 数值输入逻辑回归。新版提取局部边缘方向（HOG）、纹理和颜色分布，再用带 RBF 核的支持向量机（SVM）分类。三个配置都只用仓库里的训练照片。

## 在同一批照片上的表现

| 方法 | 验证集（1,000 张） | 测试集（1,000 张） |
| --- | ---: | ---: |
| 所有照片都猜猫 | 50.0% | 50.0% |
| 原始像素 + 逻辑回归（`pixels`） | 59.7% | 58.4% |
| 边缘、纹理、颜色 + 同一逻辑回归（`hog-logistic`） | 75.6% | 74.9% |
| 相同特征 + RBF SVM（`hog`，默认） | 81.6% | **80.3%** |

旧脚本注释里的 **59.5%** 来自当时从训练目录另切的 20%。这次三个模型都使用仓库自带的划分。训练目录排除 5 张重复照片和 3 张占位图后剩下 5,992 张，猫狗各 2,996 张。验证集和测试集各有 500 张猫、500 张狗。两组逻辑回归沿用原参数（`C=0.1`、`saga`、最多 30 轮），固定随机种子 42。原始像素版本在 30 轮时仍未收敛。[训练排除名单](data/train-exclusions.txt)

我们在验证集比较了三组 SVM 的 `(C, gamma)` 参数，`(2, 1)`、`(5, 2)`、`(10, 4)`。选定 `(5, 2)` 后在测试集评估，它认对了 415 张猫和 388 张狗。换特征这一步就让原来的逻辑回归多认对了 165 张。

## 使用指南

在仓库根目录创建 Python 3.11 或 3.12 虚拟环境并安装依赖。选图窗口需要当前 Python 支持 Tkinter。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

训练默认模型、查看独立测试结果、预测一张照片或打开选图窗口：

```sh
python src/index.py
python src/index.py --evaluate
python src/index.py --predict data/validate/cat/cat.1000.jpg
python src/window.py
```

复跑对照时，在训练和评估命令里使用同一个模型名。例如：

```sh
python src/index.py --model pixels
python src/index.py --model pixels --evaluate
python src/index.py --model hog-logistic
python src/index.py --model hog-logistic --evaluate
```

训练时打印验证集结果，并将模型保存到 `model/`。窗口优先使用新训练的 `hog.joblib`。只有原始 `cat-dog.pkl` 时，窗口仍支持原来的像素分类器。

[English README](README_EN.md)
