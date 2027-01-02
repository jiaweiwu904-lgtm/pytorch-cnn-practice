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
from model import build_model

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10: Compact DenseNet vs MobileNetV2")
    parser.add_argument("--model", choices=["both", "densenet", "mobilenetv2"], default="both")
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


def plot_efficiency_comparison(results_map, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = ["densenet", "mobilenetv2"]
    labels = ["DenseNet-CIFAR", "MobileNetV2"]
    colors = ["#2563eb", "#0d9488"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=140)

    for key, label, color in zip(names, labels, colors):
        hist = results_map[key]["history"]
        epochs = list(range(1, len(hist["test_acc"]) + 1))
        axes[0].plot(epochs, hist["test_acc"], linewidth=2, color=color, label=label)
    axes[0].set_title("CIFAR-10 Test Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    params_m = [results_map[k]["parameters"]["total"] / 1e6 for k in names]
    accs = [results_map[k]["best_test_acc"] for k in names]
    bars1 = axes[1].bar(labels, params_m, color=colors, width=0.5, alpha=0.88)
    axes[1].set_title("Parameters (M) & Best Acc")
    axes[1].set_ylabel("Parameters (Millions)")
    axes[1].set_ylim(0, max(params_m) * 1.28)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, p, a in zip(bars1, params_m, accs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, p + max(params_m) * 0.03,
            f"{p:.2f}M\n({a:.2f}%)", ha="center", fontsize=9,
        )

    latencies = [results_map[k]["inference_latency_ms"] for k in names]
    bars2 = axes[2].bar(labels, latencies, color=colors, width=0.5, alpha=0.88)
    axes[2].set_title("Single-Image Latency (ms)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_ylim(0, max(latencies) * 1.25 + 1e-6)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, lat in zip(bars2, latencies):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, lat + max(latencies) * 0.03,
            f"{lat:.3f} ms", ha="center", fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_model(model_name, args, device, project_dir):
    set_seed(args.seed)
    use_amp = (device.type == "cuda") and (not args.no_amp)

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

    model = build_model(model_name, num_classes=10).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = project_dir / "checkpoints"
    results_dir = project_dir / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{model_name}_best.pth"

    display = "DenseNet-CIFAR (k=12)" if model_name == "densenet" else "MobileNetV2 (CIFAR)"
    print(f"\n[{model_name}] Device: {get_device_name(device)} | AMP: {use_amp} | Params: {params['total']:,}")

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
    batch_latency_ms = measure_inference_ms(model, (64, 3, 32, 32), device, warmup=20, runs=100)

    plot_training_curves(
        history,
        results_dir / f"{model_name}_training_curves.png",
        title=f"{display} on CIFAR-10",
    )
    plot_sample_predictions(
        model=model,
        dataset=test_ds,
        class_names=CIFAR10_CLASSES,
        device=device,
        save_path=results_dir / f"{model_name}_sample_predictions.png",
        title=f"{display} - CIFAR-10 Predictions",
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    )

    metrics = {
        "project": f"07_{model_name}_cifar10",
        "model": display,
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
        "batch64_latency_ms": batch_latency_ms,
        "history": history,
    }
    save_metrics(metrics, results_dir / f"{model_name}_metrics.json")
    print(
        f"Done {display}: Best Acc {best_acc:.2f}% (Epoch {best_epoch}) | "
        f"Params {params['total']:,} | Lat(b=1) {latency_ms:.3f}ms | Lat(b=64) {batch_latency_ms:.3f}ms"
    )
    return metrics


def main():
    args = parse_args()
    device = get_device()
    project_dir = Path(__file__).resolve().parent

    targets = ["densenet", "mobilenetv2"] if args.model == "both" else [args.model]
    results_map = {}
    for name in targets:
        results_map[name] = run_model(name, args, device, project_dir)

    if len(results_map) == 2:
        plot_efficiency_comparison(results_map, project_dir / "results" / "efficiency_comparison.png")
        d = results_map["densenet"]
        m = results_map["mobilenetv2"]
        print(
            f"\nSummary | DenseNet: {d['best_test_acc']:.2f}% ({d['parameters']['total']:,} params, {d['inference_latency_ms']:.3f}ms) | "
            f"MobileNetV2: {m['best_test_acc']:.2f}% ({m['parameters']['total']:,} params, {m['inference_latency_ms']:.3f}ms)"
        )


if __name__ == "__main__":
    main()
