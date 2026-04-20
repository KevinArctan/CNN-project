import argparse

import torch
import torch.nn as nn

from data import get_dataloaders
from model import NUM_CLASSES
from utils import evaluate_model, load_checkpoint, print_results_table


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN on data/test.")
    parser.add_argument("--data", type=str, default="data", help="dataset root with train/ and test/")
    parser.add_argument("--checkpoint", type=str, default="model/best_model.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--confusion-matrix", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = get_dataloaders(
        args.data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model, _ = load_checkpoint(args.checkpoint, device)
    criterion = nn.CrossEntropyLoss()
    test_loss, metrics, confusion, _, _ = evaluate_model(model, test_loader, criterion, device)

    if args.confusion_matrix:
        print("Confusion matrix:")
        print(confusion)

    print_results_table(
        {
            "Accuracy": f"{metrics['Accuracy']:.2f}%",
            "Precision": f"{metrics['Precision']:.4f}",
            "Recall": f"{metrics['Recall']:.4f}",
            "F1-score": f"{metrics['F1-score']:.4f}",
            "Test Loss": f"{test_loss:.4f}",
        }
    )


if __name__ == "__main__":
    main()
