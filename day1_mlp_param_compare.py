import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28,256),
            nn.ReLU(),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )
    def forward(self,x):
        return self.model(x)
    
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )
    
    def forward(self,x):
        x=self.features(x)
        x=self.classifier(x)
        return x

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main():
    mlp = MLP()
    cnn = SimpleCNN()

    print("MLP model:")
    print(mlp)
    print("MLP params:",count_params(mlp))

    print("CNN model:")
    print(cnn)
    print("CNN params:",count_params(cnn))

    x = torch.randn(64,1,28,28)

    mlp_out = mlp(x)
    cnn_out = cnn(x)

    print("\nInput shape:",x.shape)
    print("MLP output shape:",mlp_out.shape)
    print("CNN output shape:",cnn_out.shape)

if __name__ == "__main__":
    main()



