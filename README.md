# Week 6: CNN Training and Analysis

本周主要围绕 CNN 图像分类基础展开。基于第 5 周完成的 FashionMNIST MLP 分类实验，本周进一步学习了 MLP 与 CNN 的区别、Conv2d / MaxPool2d 的原理、CNN 模型结构、实验结果分析、不同优化器和学习率对比，以及过拟合与正则化方法。

本周实验全部基于 FashionMNIST 数据集完成，训练环境为 PyTorch。由于当前环境下 PyTorch CUDA 版本与 NVIDIA driver 不匹配，实验使用 CPU 运行。

---

## 1. 本周目标

本周核心目标是从“会写 PyTorch 训练代码”进一步提升到“能理解 CNN 训练过程和实验结果”。

具体包括：

1. 理解 MLP 和 CNN 处理图像的方式有什么不同。
2. 理解 Conv2d 和 MaxPool2d 的输入输出 shape 变化。
3. 实现一个完整的 FashionMNIST CNN 分类模型。
4. 对比 MLP 和 CNN 的实验结果。
5. 比较不同 optimizer 和 learning rate 对训练效果的影响。
6. 理解过拟合、Dropout 和 weight_decay 的作用。

---

## 2. 项目目录

```text
week6_cnn_training/
├── day1_mlp_param_compare.py
├── day1_mlp_vs_cnn.md
├── day2_conv_pool_demo.py
├── day2_conv_pool_notes.md
├── day3_train_cnn.py
├── day4_result_analysis.py
├── day5_optimizer_lr_compare.py
├── day6_overfitting_demo.py
├── logs/
│   ├── cnn_train_log.csv
│   ├── mlp_vs_cnn_result.csv
│   ├── optimizer_compare.csv
│   └── overfit_compare.csv
├── figures/
│   ├── cnn_loss_curve.png
│   ├── cnn_accuracy_curve.png
│   ├── mlp_vs_cnn_bar.png
│   ├── optimizer_lr_compare.png
│   ├── overfitting_acc_curve.png
│   └── overfitting_loss_curve.png
├── models/
│   └── fashion_cnn.pth
└── README.md