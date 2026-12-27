"""Train and evaluate a 3-layer MLP on MNIST."""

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
from model import MNISTMLP

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
CLASS_NAMES = [str(i) for i in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLP on MNIST")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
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
    project_dir = Path(__file__).resolve().parent
    results_dir = project_dir / "results"
    ckpt_dir = project_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])

    train_dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=transform)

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

    model = MNISTMLP(dropout=args.dropout).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"[01_mlp_mnist] Device: {get_device_name(device)}")
    print(f"[01_mlp_mnist] Parameters: {params['total']:,} (trainable: {params['trainable']:,})")

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}
    best_acc = 0.0
    best_epoch = 0
    best_ckpt = ckpt_dir / "mlp_mnist_best.pth"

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

    plot_training_curves(history, results_dir / "training_curves.png", title="MLP on MNIST")
    plot_sample_predictions(
        model=model,
        dataset=test_dataset,
        class_names=CLASS_NAMES,
        device=device,
        save_path=results_dir / "sample_predictions.png",
        title="MLP on MNIST - Sample Predictions",
        mean=MNIST_MEAN,
        std=MNIST_STD,
    )

    metrics = {
        "project": "01_mlp_mnist",
        "model": "MNISTMLP (784-512-256-10 + BN + Dropout)",
        "dataset": "MNIST",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": get_device_name(device),
        "torch_version": torch.__version__,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "dropout": args.dropout,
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
    save_metrics(metrics, results_dir / "metrics.json")

    print(
        f"\n[Done] Best Test Acc: {best_acc:.2f}% (Epoch {best_epoch}) | "
        f"Time: {total_time:.2f}s | Single-image latency: {latency_ms:.4f} ms"
    )


if __name__ == "__main__":
    main()
