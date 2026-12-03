# 实验三 CIFAR-10 图像分类

当代人工智能作业三。使用 PyTorch 训练自建 CNN，对比随机裁剪、水平翻转和学习率调度，并测试翻转推理与 ResNet18 迁移学习。数据划分固定为 45,000 张训练图、5,000 张验证图和 10,000 张官方测试图。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `code/dataset.py`、`code/model.py`、`code/train.py` | 数据划分、自建 CNN 和训练 |
| `code/train_resnet18_frozen.py`、`code/finetune_resnet18_layer4.py` | 冻结主干与局部微调的对照 |
| `code/evaluate_final.py`、`code/evaluate_flip_tta.py` | 官方测试与翻转推理 |
| `code/analyze_results.py`、`code/occlusion_check.py` | 错例、Grad-CAM 和遮挡分析 |
| `results/` | 全量对照的验证记录与官方测试指标 |

## 环境与数据

在仓库根目录用 Windows PowerShell 运行。实验使用 Python 3.11 和 CPU 版 PyTorch。

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python code/download_data.py
& $python code/dataset.py --check-batch
```

## 复现报告中的官方测试

在新的 `runs/` 目录训练。第二条 CNN 命令使用水平翻转和分段学习率，评估时会分别统计原图和双视图预测。ResNet18 先冻结主干训练分类头，再微调最后一个残差阶段。

```powershell
& $python code/train.py --epochs 8 --threads 2 --out runs/baseline_2threads
& $python code/train.py --epochs 16 --threads 2 --augmentation flip --lr-schedule --out runs/flip_lr_schedule_16epochs

New-Item -ItemType Directory -Force models
$weights = 'models/resnet18-f37072fd.pth'
curl.exe --fail --location --output $weights https://download.pytorch.org/models/resnet18-f37072fd.pth
& $python code/train_resnet18_frozen.py --weights $weights --out runs/resnet18_frozen
& $python code/finetune_resnet18_layer4.py --weights $weights --frozen-run runs/resnet18_frozen --out runs/resnet18_layer4
& $python code/evaluate_final.py --results runs --weights $weights --out runs/final_test
```

复现八组增强与调度对照时，用 `train.py --epochs 8 --threads 2`，将 `--augmentation` 分别设为 `none`、`crop`、`flip`、`both`，每种各运行一次固定学习率和一次加 `--lr-schedule` 的训练，每组使用独立的 `--out` 目录。

## 实验结果

官方测试准确率为 75.76%（基础 CNN）、79.63%（改进 CNN，原图）、81.25%（改进 CNN，双视图）和 84.27%（微调 ResNet18）。评估脚本保存总准确率、每类准确率、混淆矩阵和逐图预测。
