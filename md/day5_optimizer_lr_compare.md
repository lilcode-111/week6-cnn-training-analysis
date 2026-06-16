# Day 5: Optimizer and Learning Rate Comparison

今天固定 CNN 模型和 FashionMNIST 数据集，对比了 SGD、SGD + Momentum、Adam 以及不同 learning rate 的训练效果。

实验结果显示，普通 SGD 收敛最慢，3 个 epoch 后 test accuracy 为 79.15%。加入 momentum 后，SGD 的效果明显提升，best test accuracy 达到 87.58%。Adam 在 lr=0.001 时表现最好，3 个 epoch 后 test accuracy 达到 90.45%。Adam 在 lr=0.0001 时收敛较慢，最终 test accuracy 为 85.61%。

这个实验说明 optimizer 和 learning rate 会显著影响模型的收敛速度和最终效果。Momentum 可以加速 SGD 的训练，而 Adam 通常在前期收敛更快。学习率过小会导致模型训练速度变慢。

Momentum
1. 梯度方向一致时，加速收敛
2. 梯度方向震荡时，减小抖动