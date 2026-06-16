import os
import csv
import matplotlib.pyplot as plt


def read_cnn_log(log_path):
    epochs = []
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []

    with open(log_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            train_accs.append(float(row["train_acc"]))
            test_losses.append(float(row["test_loss"]))
            test_accs.append(float(row["test_acc"]))

    return epochs, train_losses, train_accs, test_losses, test_accs


def plot_loss_curve(epochs, train_losses, test_losses, save_path):
    plt.figure()

    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, test_losses, marker="o", label="Test Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Loss Curve")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_accuracy_curve(epochs, train_accs, test_accs, save_path):
    train_accs_percent = [acc * 100 for acc in train_accs]
    test_accs_percent = [acc * 100 for acc in test_accs]

    plt.figure()

    plt.plot(epochs, train_accs_percent, marker="o", label="Train Accuracy")
    plt.plot(epochs, test_accs_percent, marker="o", label="Test Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("CNN Accuracy Curve")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_mlp_vs_cnn(mlp_acc, cnn_final_acc, cnn_best_acc, save_path):
    names = ["MLP", "CNN Final", "CNN Best"]
    accs = [mlp_acc * 100, cnn_final_acc * 100, cnn_best_acc * 100]

    plt.figure()

    bars = plt.bar(names, accs)

    plt.ylabel("Test Accuracy (%)")
    plt.title("MLP vs CNN on FashionMNIST")
    plt.ylim(80, 95)

    for bar, acc in zip(bars, accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{acc:.2f}%",
            ha="center",
            va="bottom"
        )

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_compare_result(save_path, mlp_acc, cnn_final_acc, cnn_best_acc, best_epoch):
    with open(save_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "model",
            "test_accuracy",
            "note"
        ])

        writer.writerow([
            "MLP",
            mlp_acc,
            "Week 5 MLP result"
        ])

        writer.writerow([
            "CNN Final",
            cnn_final_acc,
            "Week 6 CNN final epoch result"
        ])

        writer.writerow([
            "CNN Best",
            cnn_best_acc,
            f"Week 6 CNN best result at epoch {best_epoch}"
        ])


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    cnn_log_path = "logs/cnn_train_log.csv"

    epochs, train_losses, train_accs, test_losses, test_accs = read_cnn_log(cnn_log_path)

    plot_loss_curve(
        epochs,
        train_losses,
        test_losses,
        "figures/cnn_loss_curve.png"
    )

    plot_accuracy_curve(
        epochs,
        train_accs,
        test_accs,
        "figures/cnn_accuracy_curve.png"
    )

    # 你的 Week 5 MLP 测试准确率
    mlp_acc = 0.8722

    cnn_final_acc = test_accs[-1]
    cnn_best_acc = max(test_accs)
    best_epoch = epochs[test_accs.index(cnn_best_acc)]

    plot_mlp_vs_cnn(
        mlp_acc,
        cnn_final_acc,
        cnn_best_acc,
        "figures/mlp_vs_cnn_bar.png"
    )

    save_compare_result(
        "logs/mlp_vs_cnn_result.csv",
        mlp_acc,
        cnn_final_acc,
        cnn_best_acc,
        best_epoch
    )

    print("Day 4 result analysis finished.")
    print(f"MLP Test Acc: {mlp_acc * 100:.2f}%")
    print(f"CNN Final Test Acc: {cnn_final_acc * 100:.2f}%")
    print(f"CNN Best Test Acc: {cnn_best_acc * 100:.2f}% at epoch {best_epoch}")
    print(f"Final improvement over MLP: {(cnn_final_acc - mlp_acc) * 100:.2f}%")
    print(f"Best improvement over MLP: {(cnn_best_acc - mlp_acc) * 100:.2f}%")

    print("\nSaved figures:")
    print("figures/cnn_loss_curve.png")
    print("figures/cnn_accuracy_curve.png")
    print("figures/mlp_vs_cnn_bar.png")

    print("\nSaved comparison result:")
    print("logs/mlp_vs_cnn_result.csv")


if __name__ == "__main__":
    main()