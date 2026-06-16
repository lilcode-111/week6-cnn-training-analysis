在 baseline_small_data 实验中，模型最终 train accuracy 为 85.30%,test accuracy 为 80.27%，gap 为 5.03%，说明模型对小训练集存在一定过拟合迹象。

在 dropout_weight_decay 实验中，加入 Dropout(0.5) 和 weight_decay=1e-4 后，最终 train accuracy 为 80.00%，test accuracy 为 78.92%，gap 降低到 1.08%。这说明正则化确实减小了训练集和测试集之间的差距，但由于正则化较强，模型出现了一定欠拟合，因此测试准确率没有超过 baseline。

这个实验说明：正则化的作用不是保证 test accuracy 一定提高，而是在模型过拟合严重时提升泛化能力；如果正则化过强或模型本身没有严重过拟合，也可能降低模型的拟合能力。