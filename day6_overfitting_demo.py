import os
import csv
import random
import torch
import torch.nn as nn;
import matplotlib.pyplot as plt
from tqdm import tqdm
from  torch.utils.data import DataLoader, Subset
from torchvision import datasets,transforms

class FashionCNN(nn.Module):
    def __init__(self,use_dropout=False):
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

        if use_dropout:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64*7*7,128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128,10)
            )
        else:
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
    
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)

def train_one_epoch(model,dataloader,criterion,optimizer,device,desc):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(dataloader, desc=desc, ncols=100)

    for images,labels in progress_bar:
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

        current_loss = total_loss / total_samples
        current_acc = total_correct / total_samples

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            "acc": f"{current_acc * 100:.2f}%"
        })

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


def run_experiment(experiment_name,use_dropout,weight_decay,train_loader,test_loader,device,epochs):
    print("\n"+"="*80)
    print(f"Experiment: {experiment_name}")
    print(f"use_dropout={use_dropout}, weight_decay={weight_decay}")
    print("=" * 80)

    set_seed(42)
    model = FashionCNN(use_dropout=use_dropout).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = 0.001,
        weight_decay = weight_decay,
    )

    logs = []

    for epoch in range(1,epochs+1):
        train_loss,train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            desc=f"{experiment_name} Epoch [{epoch}/{epochs}]"
        )

        test_loss,test_acc = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        logs.append({
            "experiment": experiment_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "gap": train_acc - test_acc
        })

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc * 100:.2f}%, "
            f"Test Loss: {test_loss:.4f}, "
            f"Test Acc: {test_acc * 100:.2f}%,"
            f"Gap: {(train_acc - test_acc) * 100:.2f}%"
        )

    return logs


def save_logs(log_path, all_logs):
    with open(log_path, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "experiment",
            "epoch",
            "train_loss",
            "train_acc",
            "test_loss",
            "test_acc",
            "gap"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in all_logs:
            writer.writerow(row)

def plot_accuracy_curve(all_logs, save_path):
    plt.figure()
    
    experiments = sorted(set(row["experiment"] for row in all_logs))

    for exp in experiments:
        rows = [row for row in all_logs if row["experiment"] == exp]
        rows = sorted(rows, key=lambda x: x["epoch"])

        epochs = [row["epoch"] for row in rows]
        train_accs = [row["train_acc"] * 100 for row in rows]
        test_accs = [row["test_acc"] * 100 for row in rows]

        plt.plot(epochs, train_accs, marker="o", linestyle="-", label=f"{exp} train")
        plt.plot(epochs, test_accs, marker="o", linestyle="--", label=f"{exp} test") 

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Overfitting Demo: Train vs Test Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_loss_curve(all_logs, save_path):
    plt.figure()

    experiments = sorted(set(row["experiment"] for row in all_logs))

    for exp in experiments:
        rows = [row for row in all_logs if row["experiment"] == exp]
        rows = sorted(rows, key=lambda x: x["epoch"])

        epochs = [row["epoch"] for row in rows]
        train_losses = [row["train_loss"]  for row in rows]
        test_losses = [row["test_loss"]  for row in rows]

        plt.plot(epochs, train_losses, marker="o", linestyle="-", label=f"{exp} train")
        plt.plot(epochs, test_losses, marker="o", linestyle="--", label=f"{exp} test")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Overfitting Demo: Train vs Test Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def print_summary(all_logs):
    print("\n" + "=" * 80)
    print("Overfitting Summary")
    print("=" * 80)

    experiments = sorted(set(row["experiment"] for row in all_logs))

    for exp in experiments:
        rows = [row for row in all_logs if row["experiment"] == exp]
        rows = sorted(rows, key=lambda x: x["epoch"])

        final = rows[-1]
        best = max(rows, key=lambda x: x["test_acc"])

        print(
            f"{exp}: "
            f"Final Train Acc = {final['train_acc'] * 100:.2f}%, "
            f"Final Test Acc = {final['test_acc'] * 100:.2f}%, "
            f"Final Gap = {final['gap'] * 100:.2f}%, "
            f"Best Test Acc = {best['test_acc'] * 100:.2f}% at epoch {best['epoch']}"
        )

def main():
    os.makedirs("logs",exist_ok=True)
    os.makedirs("figures",exist_ok=True)

    batch_size = 64
    epochs = 10

    device = torch.device("cpu")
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

    set_seed(42)
    small_train_indices = list(range(1000))
    small_train_dataset = Subset(train_dataset,small_train_indices)


    train_loader = DataLoader(
    dataset=small_train_dataset,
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

    all_logs  = []

    baseline_logs = run_experiment(
            experiment_name = "baseline_small_data",
            use_dropout = False,
            weight_decay = 0.0,
            train_loader = train_loader,
            test_loader = test_loader,
            device = device,
            epochs = epochs
    )

    regularized_logs = run_experiment(
            experiment_name = "dropout_weight_decay",
            use_dropout = True,
            weight_decay = 1e-4,
            train_loader = train_loader,
            test_loader = test_loader,
            device = device,
            epochs = epochs
    )

    all_logs.extend(baseline_logs)
    all_logs.extend(regularized_logs)

    save_logs("logs/overfit_compare.csv", all_logs)

    plot_accuracy_curve(all_logs,"figures/overfitting_acc_curve.png")
    plot_loss_curve(all_logs,"figures/overfitting_loss_curve.png")

    print_summary(all_logs)

    print("\nSaved log to: logs/overfit_compare.csv")
    print("Saved figure to: figures/overfitting_acc_curve.png")
    print("Saved figure to: figures/overfitting_loss_curve.png")



if __name__ == "__main__":
    main()
