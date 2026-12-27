"""Train and evaluate LeNet-5 on MNIST or Fashion-MNIST."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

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
from model import LeNet5

DATASET_META = {
    "mnist": {
        "cls": datasets.MNIST,
        "mean": (0.1307,),
        "std": (0.3081,),
        "classes": [str(i) for i in range(10)],
        "display": "MNIST",
    },
    "fashion_mnist": {
        "cls": datasets.FashionMNIST,
        "mean": (0.2860,),
        "std": (0.3530,),
        "classes": [
            "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ],
        "display": "Fashion-MNIST",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LeNet-5 on MNIST / Fashion-MNIST")
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=list(DATASET_META.keys()),
        help="Target dataset",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Use original 1998 Tanh + AvgPool instead of ReLU + MaxPool",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0 if sys.platform == "win32" else 2,
        help="DataLoader workers",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset cache dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    meta = DATASET_META[args.dataset]

    project_dir = Path(__file__).resolve().parent
    results_dir = project_dir / "results"
    ckpt_dir = project_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])

    train_dataset = meta["cls"](root=args.data_dir, train=True, download=True, transform=transform)
    test_dataset = meta["cls"](root=args.data_dir, train=False, download=True, transform=transform)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    modern = not args.classic
    model = LeNet5(in_channels=1, num_classes=10, modern=modern).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    variant_tag = "ReLU+MaxPool" if modern else "Tanh+AvgPool"
    prefix = args.dataset
    print(f"[02_lenet5_{prefix}] Device: {get_device_name(device)} | Variant: {variant_tag}")
    print(f"[02_lenet5_{prefix}] Parameters: {params['total']:,} (trainable: {params['trainable']:,})")

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}
    best_acc = 0.0
    best_epoch = 0
    best_ckpt = ckpt_dir / f"lenet5_{prefix}_best.pth"

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["test_loss"].append(round(test_loss, 4))
        history["test_acc"].append(round(test_acc, 2))
        history["lr"].append(round(current_lr, 6))

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}% | "
            f"LR: {current_lr:.5f} | {ep_time:.2f}s"
        )

    total_time = round(time.perf_counter() - t0, 2)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    latency_ms = measure_inference_ms(model, (1, 1, 28, 28), device)

    plot_training_curves(
        history,
        results_dir / f"{prefix}_training_curves.png",
        title=f"LeNet-5 ({variant_tag}) on {meta['display']}",
    )
    plot_sample_predictions(
        model=model,
        dataset=test_dataset,
        class_names=meta["classes"],
        device=device,
        save_path=results_dir / f"{prefix}_sample_predictions.png",
        title=f"LeNet-5 on {meta['display']} - Sample Predictions",
        mean=meta["mean"],
        std=meta["std"],
    )

    metrics = {
        "project": f"02_lenet5_{prefix}",
        "model": f"LeNet-5 ({variant_tag})",
        "dataset": meta["display"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": get_device_name(device),
        "torch_version": torch.__version__,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "variant": variant_tag,
            "optimizer": "Adam (weight_decay=1e-4)",
            "scheduler": "CosineAnnealingLR",
            "seed": args.seed,
        },
        "parameters": params,
        "best_test_acc": round(best_acc, 2),
        "best_epoch": best_epoch,
        "final_train_acc": history["train_acc"][-1],
        "final_test_acc": history["test_acc"][-1],
        "training_time_sec": total_time,
        "inference_latency_ms": latency_ms,
        "history": history,
    }
    save_metrics(metrics, results_dir / f"{prefix}_metrics.json")

    print(
        f"\n[Done] Best Test Acc on {meta['display']}: {best_acc:.2f}% (Epoch {best_epoch}) | "
        f"Time: {total_time:.2f}s | Single-image latency: {latency_ms:.4f} ms"
    )


if __name__ == "__main__":
    main()
