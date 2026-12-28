import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.utils import (
    count_parameters,
    evaluate,
    get_device,
    get_device_name,
    measure_inference_ms,
    plot_sample_predictions,
    plot_training_curves,
    save_metrics,
    set_seed,
    train_one_epoch,
)
from model import build_baseline_cnn, build_modern_cnn

FMNIST_MEAN = (0.2860,)
FMNIST_STD = (0.3530,)
FMNIST_CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Fashion-MNIST ablation: Baseline vs Modern CNN")
    parser.add_argument("--variant", choices=["both", "baseline", "modern"], default="both")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 2)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    return parser.parse_args()


def get_datasets(data_dir, use_aug):
    train_tfms = []
    if use_aug:
        train_tfms.extend([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    train_tfms.extend([
        transforms.ToTensor(),
        transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
    ])
    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
    ])

    train_ds = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transforms.Compose(train_tfms)
    )
    test_ds = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=test_tfms
    )
    return train_ds, test_ds


def plot_ablation_comparison(results_map, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=140)
    styles = {
        "baseline": ("Baseline SimpleCNN", "#dc2626"),
        "modern": ("ModernCNN (BN+Drop+Aug)", "#2563eb"),
    }

    for key, (label, color) in styles.items():
        if key not in results_map:
            continue
        hist = results_map[key]["history"]
        epochs = list(range(1, len(hist["test_acc"]) + 1))
        axes[0].plot(epochs, hist["train_acc"], linestyle="--", alpha=0.65, color=color, label=f"{label} Train")
        axes[0].plot(epochs, hist["test_acc"], marker="o", linewidth=2, color=color, label=f"{label} Test")
        axes[1].plot(epochs, hist["test_loss"], marker="s", linewidth=2, color=color, label=f"{label} Test Loss")

    axes[0].set_title("Fashion-MNIST Accuracy: Baseline vs ModernCNN")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Test Loss Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_experiment(variant, args, device, project_dir):
    set_seed(args.seed)
    is_modern = variant == "modern"

    train_ds, test_ds = get_datasets(args.data_dir, use_aug=is_modern)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0,
    )

    model = (build_modern_cnn(10, args.dropout) if is_modern else build_baseline_cnn(10)).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4 if is_modern else 0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_dir = project_dir / "checkpoints"
    results_dir = project_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{variant}_best.pth"

    model_label = "ModernCNN (BN+Dropout+Aug)" if is_modern else "Baseline SimpleCNN"
    print(f"\n[{variant}] Device: {get_device_name(device)} | Params: {params['total']:,}")

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}
    best_acc = 0.0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["test_loss"].append(round(test_loss, 4))
        history["test_acc"].append(round(test_acc, 2))
        history["lr"].append(round(lr_now, 6))

        if test_acc >= best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train {train_loss:.4f} ({train_acc:.2f}%) | "
            f"Test {test_loss:.4f} ({test_acc:.2f}%) | "
            f"LR {lr_now:.5f} | {time.perf_counter() - ep_t0:.2f}s"
        )

    total_time = round(time.perf_counter() - t0, 2)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    latency_ms = measure_inference_ms(model, (1, 1, 28, 28), device, warmup=20, runs=100)

    plot_training_curves(
        history,
        results_dir / f"{variant}_training_curves.png",
        title=f"{model_label} on Fashion-MNIST",
    )
    plot_sample_predictions(
        model=model,
        dataset=test_ds,
        class_names=FMNIST_CLASSES,
        device=device,
        save_path=results_dir / f"{variant}_sample_predictions.png",
        title=f"{model_label} - Fashion-MNIST Predictions",
        mean=FMNIST_MEAN,
        std=FMNIST_STD,
    )

    metrics = {
        "project": f"03_modern_cnn_{variant}",
        "model": model_label,
        "dataset": "Fashion-MNIST",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": get_device_name(device),
        "torch_version": torch.__version__,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "use_bn": is_modern,
            "dropout": args.dropout if is_modern else 0.0,
            "augmentation": "RandomCrop(28, pad=4) + RandomHorizontalFlip" if is_modern else "None",
            "weight_decay": 1e-4 if is_modern else 0.0,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "seed": args.seed,
        },
        "parameters": params,
        "best_test_acc": round(best_acc, 2),
        "best_epoch": best_epoch,
        "final_train_acc": history["train_acc"][-1],
        "final_test_acc": history["test_acc"][-1],
        "generalization_gap": round(history["train_acc"][-1] - history["test_acc"][-1], 2),
        "training_time_sec": total_time,
        "inference_latency_ms": latency_ms,
        "history": history,
    }
    save_metrics(metrics, results_dir / f"{variant}_metrics.json")
    print(f"Done {model_label}: Best Test Acc {best_acc:.2f}% (Epoch {best_epoch}) | {total_time:.2f}s | {latency_ms:.4f} ms")
    return metrics


def main():
    args = parse_args()
    device = get_device()
    project_dir = Path(__file__).resolve().parent

    variants = ["baseline", "modern"] if args.variant == "both" else [args.variant]
    results_map = {}
    for v in variants:
        results_map[v] = run_experiment(v, args, device, project_dir)

    if len(results_map) == 2:
        plot_ablation_comparison(results_map, project_dir / "results" / "ablation_comparison.png")
        b = results_map["baseline"]["best_test_acc"]
        m = results_map["modern"]["best_test_acc"]
        print(f"\nSummary | Baseline: {b:.2f}% -> ModernCNN: {m:.2f}% (delta: {m - b:+.2f}%)")


if __name__ == "__main__":
    main()
