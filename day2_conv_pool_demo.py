import torch
import torch.nn as nn

def demo_conv_pool_shape():
    print("===Demo1: Conv2d and MaxPool2d Shape =====")

    x=torch.randn(64,1,28,28)

    conv1 = nn.Conv2d(
        in_channels= 1,
        out_channels=32,
        kernel_size=3,
        stride=1,
        padding=1
    )

    pool1 = nn.MaxPool2d(kernel_size=2,stride=2)

    y=conv1(x)
    z=pool1(y)

    print("input shape:      ", x.shape)
    print("after conv1 shape:", y.shape)
    print("after pool1 shape:", z.shape)

def demo_two_conv_pool_layers():
    print("\n===== Demo 2: Two Conv + Pool Layers =====")

    x = torch.randn(64,1,28,28)

    conv1 = nn.Conv2d(1,32,kernel_size=3,stride=1,padding=1)
    pool1 = nn.MaxPool2d(kernel_size=2,stride=2)

    conv2 = nn.Conv2d(32,64,kernel_size=3,stride=1,padding=1)
    pool2 = nn.MaxPool2d(kernel_size=2,stride=2)

    flatten = nn.Flatten()

    x1 = conv1(x)
    x2 = pool1(x1)

    x3 = conv2(x2)
    x4 = pool2(x3)

    x5 = flatten(x4)

    print("input shape:       ", x.shape)
    print("after conv1 shape: ", x1.shape)
    print("after pool1 shape: ", x2.shape)
    print("after conv2 shape: ", x3.shape)
    print("after pool2 shape: ", x4.shape)
    print("after flatten shape:", x5.shape)

def demo_maxpool_manual():
    print("\n===== Demo 3: Manual MaxPool2d Example =====")

    x = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 1, 2, 3],
        [4, 5, 6, 7]
    ],dtype = torch.float32)

    print("original 2D tensor:")
    print(x)

    x = x.view(1,1,4,4)

    pool = nn.MaxPool2d(kernel_size=2,stride=2)

    y = pool(x)

    print("\nafter MaxPool2d(2):")
    print(y)

    print("\nafter squeeze:")
    print(y.squeeze())

def demo_kernel_padding_difference():
    print("\n===== Demo 4: Different Kernel Size and Padding =====")

    x = torch.randn(64,1,28,28)

    conv_3_pad_1 = nn.Conv2d(1,32,kernel_size=3,stride=1,padding=1)
    conv_5_pad_2 = nn.Conv2d(1,32,kernel_size=5,stride=1,padding=2)
    conv_4_pad_1 = nn.Conv2d(1,32,kernel_size=4,stride=1,padding=1)
    conv_4_pad_2 = nn.Conv2d(1,32,kernel_size=4,stride=1,padding=2)

    y1 = conv_3_pad_1(x)
    y2 = conv_5_pad_2(x)
    y3 = conv_4_pad_1(x)
    y4 = conv_4_pad_2(x)

    print("input shape:                 ", x.shape)
    print("kernel=3, padding=1 shape:   ", y1.shape)
    print("kernel=5, padding=2 shape:   ", y2.shape)
    print("kernel=4, padding=1 shape:   ", y3.shape)
    print("kernel=4, padding=2 shape:   ", y4.shape)

def main():
    demo_conv_pool_shape()
    demo_two_conv_pool_layers()
    demo_maxpool_manual()
    demo_kernel_padding_difference()

if __name__ == "__main__":
    main()