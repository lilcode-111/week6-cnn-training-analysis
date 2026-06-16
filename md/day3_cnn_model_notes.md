# Day 3: CNN Model Training

今天实现了一个 FashionMNIST CNN 分类模型。模型由 features 和 classifier 两部分组成。

features 部分包括两组 Conv2d + ReLU + MaxPool2d：

- Conv2d(1, 32, kernel_size=3, padding=1)
- MaxPool2d(2)
- Conv2d(32, 64, kernel_size=3, padding=1)
- MaxPool2d(2)

输入图像 shape 为 `[64, 1, 28, 28]`，经过两次卷积和池化后变成 `[64, 64, 7, 7]`，Flatten 后变成 `[64, 3136]`，再通过 Linear 层输出 10 个类别的 logits。

训练 5 个 epoch 后，train loss 从 0.4525 降到 0.1952，test accuracy 从 86.07% 提升到 90.61%，最高达到 90.97%。相比上一周的 MLP 结果，CNN 在 FashionMNIST 上表现更好，说明卷积结构更适合图像任务。