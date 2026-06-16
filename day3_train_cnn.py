import os
import torch
import csv
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
    
        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels= 1,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),

            nn.Conv2d(
                in_channels= 32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2)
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
    
def train_one_epoch(model,dataloader,criterion,optimizer,device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images,labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item()*batch_size
        total_correct +=(logits.argmax(dim=1)==labels).sum().item()
        total_samples +=batch_size

    avg_loss = total_loss/total_samples
    accuracy = total_correct/total_samples

    return avg_loss, accuracy


def evaluate(model,dataloader,criterion,device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images,labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits,labels)

            batch_size = images.size(0)

            total_loss +=loss.item()*batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss/total_samples
    accuracy = total_correct/total_samples
    return avg_loss,accuracy

def save_log(log_path, logs):
     with open(log_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_acc",
            "test_loss",
            "test_acc"
        ])

        for row in logs:
            writer.writerow(row)


def main():
    os.makedirs("logs",exist_ok=True)
    os.makedirs("models",exist_ok=True)

    batch_size = 64
    epochs = 5
    learning_rate = 0.001

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:",device)

    transform = transforms.ToTensor()

    DATA_ROOT = "../week5_pytorch/data"
    train_dataset = datasets.FashionMNIST(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_ROOT,
        train=False,
        download=False,
        transform=transform
    )

    train_loader = DataLoader(
    dataset=train_dataset,
    batch_size= batch_size,
    shuffle=True,
    num_workers=0
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size= batch_size,
        shuffle=False,
        num_workers=0
    )

    model = FashionCNN().to(device)

    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = learning_rate
    )

    logs = []
    for epoch in range(1,epochs+1):
        train_loss,train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        test_loss,test_acc = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        logs.append([
            epoch,
            train_loss,
            train_acc,
            test_loss,
            test_acc
        ])

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc * 100:.2f}%, "
            f"Test Loss: {test_loss:.4f}, "
            f"Test Acc: {test_acc * 100:.2f}%"
        )


    save_log("logs/cnn_train_log.csv",logs)

    torch.save(model.state_dict(),"models/fashion_cnn.pth")

    print("\nTraining finished.")
    print("Log saved to: logs/cnn_train_log.csv")
    print("Model saved to: models/fashion_cnn.pth")


if __name__ == "__main__":
    main()
