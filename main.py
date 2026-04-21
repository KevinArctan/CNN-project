import argparse
import os
import time

import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

matplotlib.use("Agg")

from data import build_transforms, get_dataloaders
from model import NUM_CLASSES, Net
from utils import (
    ensure_dir,
    estimate_flops,
    evaluate_model,
    get_model_size_mb,
    load_checkpoint,
    measure_inference_time,
    measure_parameters,
    plot_confusion_matrix,
    plot_curves,
    print_results_table,
    save_checkpoint,
    save_experiment_config,
    save_results_table,
    save_training_history,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a pure CNN on GTSRB.")
    parser.add_argument("--data", type=str, default="data", help="dataset root with train/ and test/")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint", type=str, default="model/best_model.pth")
    parser.add_argument("--image", type=str, default=None, help="optional image path for single-image prediction")
    parser.add_argument("--output-dir", type=str, default="outputs", help="folder for plots and metric tables")
    parser.add_argument("--patience", type=int, default=8, help="early stopping patience on validation accuracy")
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    # 单个 epoch 的训练过程：前向传播、反向传播、参数更新
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def predict_image(image_path, checkpoint_path, device):
    # 单张图片推理：读取图片、预处理、输出预测类别和置信度
    model, classes = load_checkpoint(checkpoint_path, device)
    transform = build_transforms(train=False)

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = probs.max(dim=1)

    class_name = classes[pred_idx.item()] if pred_idx.item() < len(classes) else str(pred_idx.item())
    print(f"Prediction: class={class_name}, confidence={confidence.item():.4f}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.image:
        predict_image(args.image, args.checkpoint, device)
        return

    # 读取训练集、验证集和测试集
    train_loader, val_loader, test_loader, classes = get_dataloaders(
        args.data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        seed=args.seed,
    )
    print(f"Classes: {len(classes)}")
    if len(classes) != NUM_CLASSES:
        print(f"Warning: expected {NUM_CLASSES} classes for GTSRB, found {len(classes)} classes.")

    model = Net(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # 当验证集损失不再下降时，自动减小学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    experiment_config = {
        "data": os.path.abspath(args.data),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "checkpoint": os.path.abspath(args.checkpoint),
        "output_dir": os.path.abspath(args.output_dir),
        "device": str(device),
        "num_classes": len(classes),
        "train_split": "0.8",
        "validation_split": "0.2",
        "model": model.__class__.__name__,
        "loss_function": criterion.__class__.__name__,
        "optimizer": optimizer.__class__.__name__,
        "scheduler": scheduler.__class__.__name__,
        "early_stopping_patience": args.patience,
    }
    save_experiment_config(experiment_config, args.output_dir)

    best_accuracy = 0.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    epoch_times = []
    training_start_time = time.perf_counter()

    # 训练阶段：每个 epoch 后在验证集上评估，并按验证集表现保存最佳模型
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, metrics, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        val_accuracy = metrics["Accuracy"]
        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        epoch_duration = time.perf_counter() - epoch_start_time
        epoch_times.append(epoch_duration)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train loss: {train_loss:.4f} | "
            f"validation loss: {val_loss:.4f} | "
            f"validation accuracy: {val_accuracy:.2f}% | "
            f"lr: {current_lr:.6f} | "
            f"time: {epoch_duration:.2f}s"
        )

        is_better_accuracy = val_accuracy > best_accuracy
        is_same_accuracy_better_loss = val_accuracy == best_accuracy and val_loss < best_val_loss
        if is_better_accuracy or is_same_accuracy_better_loss:
            best_accuracy = val_accuracy
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(args.checkpoint, model, classes, best_accuracy)
            print(f"Saved best model to {args.checkpoint}")
        else:
            epochs_without_improvement += 1

        # 若验证集长期无提升，则提前停止训练
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    total_training_time = time.perf_counter() - training_start_time
    average_epoch_time = total_training_time / max(len(epoch_times), 1)

    save_training_history(history, args.output_dir)
    plot_curves(history, args.output_dir)

    # 训练结束后，只在测试集上对最佳模型做一次最终评估
    best_model, best_classes = load_checkpoint(args.checkpoint, device)
    test_loss, metrics, conf_mat, _, _ = evaluate_model(best_model, test_loader, criterion, device)

    # 统计模型复杂度与推理效率
    complexity_results = {
        "Params": f"{measure_parameters(best_model) / 1e6:.4f} M",
        "FLOPs": f"{estimate_flops(best_model, device) / 1e6:.4f} M",
        "Inference Time": f"{measure_inference_time(best_model, device):.4f} ms",
        "Model Size": f"{get_model_size_mb(args.checkpoint):.4f} MB",
    }

    result_table = {
        "Accuracy": f"{metrics['Accuracy']:.2f}%",
        "Precision": f"{metrics['Precision']:.4f}",
        "Recall": f"{metrics['Recall']:.4f}",
        "F1-score": f"{metrics['F1-score']:.4f}",
        "Params": complexity_results["Params"],
        "FLOPs": complexity_results["FLOPs"],
        "Inference Time": complexity_results["Inference Time"],
        "Model Size": complexity_results["Model Size"],
        "Total Training Time": f"{total_training_time:.2f} s",
        "Average Epoch Time": f"{average_epoch_time:.2f} s",
        "Best Validation Accuracy": f"{best_accuracy:.2f}%",
        "Best Validation Loss": f"{best_val_loss:.4f}",
        "Best Test Loss": f"{test_loss:.4f}",
        "Checkpoint": os.path.abspath(args.checkpoint),
    }

    print("\nFinal Test Results")
    print_results_table(result_table)
    save_results_table(result_table, args.output_dir)
    plot_confusion_matrix(conf_mat, best_classes, args.output_dir)
    print(f"\nSaved plots and tables to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
