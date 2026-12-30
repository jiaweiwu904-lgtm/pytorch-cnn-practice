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
from model import GoogLeNet

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train GoogLeNet on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 2)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def get_datasets(data_dir):
    train_tfms = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tfms)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tfms)
    return train_ds, test_ds


def train_epoch_amp(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        running_loss += loss.item() * bs
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += bs

    return running_loss / total, 100.0 * correct / total


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    use_amp = (device.type == "cuda") and (not args.no_amp)

    project_dir = Path(__file__).resolve().parent
    ckpt_dir = project_dir / "checkpoints"
    results_dir = project_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "googlenet_best.pth"

    train_ds, test_ds = get_datasets(args.data_dir)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0,
    )

    model = GoogLeNet(num_classes=10).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Device: {get_device_name(device)} | AMP: {use_amp} | Params: {params['total']:,}")

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}
    best_acc = 0.0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        if use_amp:
            train_loss, train_acc = train_epoch_amp(model, train_loader, criterion, optimizer, scaler, device)
        else:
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
    latency_ms = measure_inference_ms(model, (1, 3, 32, 32), device, warmup=20, runs=100)

    plot_training_curves(
        history,
        results_dir / "training_curves.png",
        title="GoogLeNet (Inception) on CIFAR-10",
    )
    plot_sample_predictions(
        model=model,
        dataset=test_ds,
        class_names=CIFAR10_CLASSES,
        device=device,
        save_path=results_dir / "sample_predictions.png",
        title="GoogLeNet - CIFAR-10 Predictions",
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    )

    metrics = {
        "project": "05_googlenet_cifar10",
        "model": "GoogLeNet (Inception v1 + BN)",
        "dataset": "CIFAR-10",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": get_device_name(device),
        "torch_version": torch.__version__,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": "SGD (momentum=0.9, weight_decay=5e-4)",
            "scheduler": "CosineAnnealingLR",
            "amp": use_amp,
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
    print(f"\nDone | GoogLeNet Best Test Acc: {best_acc:.2f}% (Epoch {best_epoch}) | {total_time:.2f}s | {latency_ms:.4f} ms")


if __name__ == "__main__":
    main()
