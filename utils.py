import csv
import os
import time

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.profiler import ProfilerActivity, profile

from model import NUM_CLASSES, Net


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_checkpoint(path, model, classes, accuracy):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": classes,
            "accuracy": accuracy,
        },
        path,
    )


def load_checkpoint(path, device):
    # 加载训练得到的最佳模型权重，用于测试或单张图片推理
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = Net(num_classes=NUM_CLASSES).to(device)

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        classes = checkpoint.get("classes", [str(i) for i in range(NUM_CLASSES)])
    else:
        model.load_state_dict(checkpoint)
        classes = [str(i) for i in range(NUM_CLASSES)]

    model.eval()
    return model, classes


def evaluate_model(model, loader, criterion, device):
    # 在验证集或测试集上计算损失、预测结果和评价指标
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

            total_loss += loss.item() * images.size(0)
            predictions.extend(preds.cpu().tolist())
            targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    # 使用 sklearn 统一计算分类评价指标
    metrics = {
        "Accuracy": accuracy_score(targets, predictions) * 100.0,
        "Precision": precision_score(targets, predictions, average="macro", zero_division=0),
        "Recall": recall_score(targets, predictions, average="macro", zero_division=0),
        "F1-score": f1_score(targets, predictions, average="macro", zero_division=0),
    }
    conf_mat = confusion_matrix(targets, predictions, labels=list(range(NUM_CLASSES)))
    return avg_loss, metrics, conf_mat, targets, predictions


def save_training_history(history, output_dir):
    # 保存每个 epoch 的训练/验证记录，便于后续画曲线和写实验报告
    history_path = os.path.join(output_dir, "training_history.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy"])
        for epoch, train_loss, val_loss, val_accuracy in zip(
            history["epochs"], history["train_loss"], history["val_loss"], history["val_accuracy"]
        ):
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_accuracy:.4f}"])


def plot_curves(history, output_dir):
    # 分别绘制训练损失、验证损失和验证准确率曲线
    train_loss_path = os.path.join(output_dir, "train_loss.png")
    val_loss_path = os.path.join(output_dir, "val_loss.png")
    val_acc_path = os.path.join(output_dir, "val_acc.png")

    plt.figure(figsize=(8, 5))
    plt.plot(history["epochs"], history["train_loss"], marker="o")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(train_loss_path, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epochs"], history["val_loss"], marker="o", color="tab:orange")
    plt.title("Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(val_loss_path, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epochs"], history["val_accuracy"], marker="o", color="tab:green")
    plt.title("Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(val_acc_path, dpi=200)
    plt.close()


def plot_confusion_matrix(conf_mat, class_names, output_dir):
    # 保存混淆矩阵热力图，便于观察易混淆类别
    output_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.figure(figsize=(14, 12))
    plt.imshow(conf_mat, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar(fraction=0.046, pad=0.04)
    ticks = range(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=6)
    plt.yticks(ticks, class_names, fontsize=6)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def measure_parameters(model):
    # 参数量用于衡量模型规模
    return sum(parameter.numel() for parameter in model.parameters())


def estimate_flops(model, device):
    # 使用 torch profiler 估计一次前向传播的 FLOPs
    model.eval()
    dummy_input = torch.randn(1, 3, 32, 32, device=device)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with torch.no_grad():
        with profile(activities=activities, with_flops=True) as prof:
            model(dummy_input)

    return sum(getattr(event, "flops", 0) for event in prof.key_averages())


def measure_inference_time(model, device, runs=100, warmup=10):
    # 多次前向传播取平均，估计单张图片推理时间
    model.eval()
    dummy_input = torch.randn(1, 3, 32, 32, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        for _ in range(runs):
            model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.perf_counter()

    return (end_time - start_time) * 1000.0 / runs


def get_model_size_mb(checkpoint_path):
    # 直接读取 .pth 文件大小作为模型存储开销
    return os.path.getsize(checkpoint_path) / (1024 * 1024)


def save_results_table(results, output_dir):
    # 将最终结果同时保存为 csv 和 txt，方便报告引用
    csv_path = os.path.join(output_dir, "results.csv")
    txt_path = os.path.join(output_dir, "results.txt")
    column_width = max(max(len(metric) for metric in results), len("Metric")) + 2

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Metric", "Value"])
        for metric, value in results.items():
            writer.writerow([metric, value])

    with open(txt_path, "w", encoding="utf-8") as txt_file:
        txt_file.write(f"{'Metric':<{column_width}}Value\n")
        txt_file.write("-" * (column_width + 16) + "\n")
        for metric, value in results.items():
            txt_file.write(f"{metric:<{column_width}}{value}\n")


def print_results_table(results):
    column_width = max(max(len(metric) for metric in results), len("Metric")) + 2
    print(f"{'Metric':<{column_width}}Value")
    print("-" * (column_width + 16))
    for metric, value in results.items():
        print(f"{metric:<{column_width}}{value}")


def save_experiment_config(config, output_dir, filename="experiment_config.txt"):
    # 保存本轮实验超参数与训练设置，便于复现实验
    output_path = os.path.join(output_dir, filename)
    with open(output_path, "w", encoding="utf-8") as txt_file:
        txt_file.write("Experiment Configuration\n")
        txt_file.write("=" * 30 + "\n")
        for key, value in config.items():
            txt_file.write(f"{key}: {value}\n")
