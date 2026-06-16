# Day 4: Experiment Result Analysis

今天对 Day 3 训练得到的 CNN 结果进行了分析。

CNN 在 FashionMNIST 上训练 5 个 epoch 后，train loss 从 0.4525 降到 0.1952，train accuracy 从 83.66% 提升到 92.69%。测试集 accuracy 从 86.07% 提升到 90.61%，最高在第 4 个 epoch 达到 90.97%。

相比第 5 周 MLP 的 87.22% 测试准确率，CNN 最终提升约 3.39 个百分点，最高提升约 3.75 个百分点。这说明 CNN 相比 MLP 更适合图像分类任务，因为它通过卷积层保留了图像的二维空间结构，并可以提取局部特征。

同时可以观察到，第 5 个 epoch 中 train accuracy 继续上升，但 test accuracy 从 90.97% 降到 90.61%，test loss 也略有上升。这可能说明模型开始出现轻微过拟合，也为 Day 6 的过拟合实验做了铺垫。