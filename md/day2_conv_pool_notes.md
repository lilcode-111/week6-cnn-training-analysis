# Day 2: Conv2d and MaxPool2d

## 1. Conv2d 的作用

Conv2d 是 CNN 中的卷积层，主要用于提取图像的局部特征。卷积核会在图像上滑动，每次关注一个局部区域，例如 3×3。

## 2. Conv2d 的参数

`nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)`

- `in_channels`：输入特征图的通道数
- `out_channels`：输出特征图的通道数，也等于卷积核个数
- `kernel_size`：卷积核大小
- `stride`：卷积核每次移动的步长
- `padding`：在输入图像边缘补 0 的圈数

## 3. MaxPool2d 的作用

MaxPool2d 是池化层，主要用于降低特征图的空间尺寸。它不会改变通道数，只会改变 height 和 width。

例如：

`MaxPool2d(2)` 会将 28×28 变成 14×14。

## 4. CNN 前半部分的 shape 变化

输入：

`[64, 1, 28, 28]`

经过第一层卷积：

`[64, 32, 28, 28]`

经过第一层池化：

`[64, 32, 14, 14]`

经过第二层卷积：

`[64, 64, 14, 14]`

经过第二层池化：

`[64, 64, 7, 7]`

最后 Flatten：

`[64, 3136]`

## 5. 总结

Conv2d 负责提取局部特征，通常让通道数增加；MaxPool2d 负责降采样，通常让特征图的高和宽变小。