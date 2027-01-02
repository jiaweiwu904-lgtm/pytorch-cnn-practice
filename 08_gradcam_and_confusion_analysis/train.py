import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    plot_training_curves,
    save_metrics,
    set_seed,
    train_one_epoch,
)
from gradcam import GradCAM, overlay_heatmap

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet18CIFAR(nn.Module):
    # Matches 06_resnet18_senet_cifar10/model.py state_dict keys exactly
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return self.fc(torch.flatten(out, 1))


def parse_args():
    default_ckpt = REPO_ROOT / "06_resnet18_senet_cifar10" / "checkpoints" / "resnet18_best.pth"
    parser = argparse.ArgumentParser(description="Grad-CAM and Confusion Matrix analysis on CIFAR-10")
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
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


def train_fallback(model, train_loader, test_loader, args, device, ckpt_path, results_dir):
    epochs = args.epochs
    use_amp = (device.type == "cuda") and (not args.no_amp)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}
    best_acc = 0.0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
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
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train {train_loss:.4f} ({train_acc:.2f}%) | "
            f"Test {test_loss:.4f} ({test_acc:.2f}%) | {time.perf_counter() - ep_t0:.2f}s"
        )

    train_sec = round(time.perf_counter() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    plot_training_curves(history, results_dir / "training_curves.png", title="ResNet-18 on CIFAR-10")
    return history, train_sec


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    for inputs, targets in loader:
        logits = model(inputs.to(device, non_blocking=True))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(targets.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def compute_confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    return cm, cm_norm


def plot_confusion_matrix(cm_norm, class_names, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=140)
    im = ax.imshow(cm_norm * 100.0, cmap="Blues", vmin=0.0, vmax=100.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Accuracy (%)")

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("CIFAR-10 Normalized Confusion Matrix (%) - ResNet-18")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j] * 100.0
            color = "white" if val > 55.0 else "#111827"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def denormalize(img_t):
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    vis = (img_t.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return vis.permute(1, 2, 0).numpy()


def select_gradcam_indices(y_true, y_pred, num_correct=6, num_wrong=2):
    chosen = []
    seen_classes = set()
    for idx, (t, p) in enumerate(zip(y_true, y_pred)):
        if t == p and int(t) not in seen_classes:
            chosen.append(idx)
            seen_classes.add(int(t))
            if len(chosen) >= num_correct:
                break

    wrong_ids = [idx for idx, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
    chosen.extend(wrong_ids[:num_wrong])
    return chosen


def plot_gradcam_grid(model, dataset, indices, device, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cam_engine = GradCAM(model, model.layer4[-1])
    rows = 4
    cols = 4  # 2 samples per row: [Original, Grad-CAM, Original, Grad-CAM]
    fig, axes = plt.subplots(rows, cols, figsize=(9.2, 9.2), dpi=140)
    fig.suptitle("ResNet-18 Grad-CAM Heatmaps on CIFAR-10 (layer4[-1])", fontsize=12.5, fontweight="bold")

    for slot in range(rows * 2):
        r = slot // 2
        c0 = (slot % 2) * 2
        ax_orig = axes[r, c0]
        ax_cam = axes[r, c0 + 1]

        if slot >= len(indices):
            ax_orig.axis("off")
            ax_cam.axis("off")
            continue

        img, target = dataset[indices[slot]]
        target_idx = int(target)
        cam, pred_idx, conf = cam_engine.generate(img.unsqueeze(0).to(device))
        rgb = denormalize(img)
        blended = overlay_heatmap(rgb, cam, alpha=0.45)

        ok = pred_idx == target_idx
        color = "#1b7f3a" if ok else "#c62828"

        ax_orig.imshow(rgb)
        ax_orig.set_title(f"True: {CIFAR10_CLASSES[target_idx]}", fontsize=8.5)
        ax_orig.axis("off")

        ax_cam.imshow(blended)
        ax_cam.set_title(f"Pred: {CIFAR10_CLASSES[pred_idx]} ({conf:.0f}%)", fontsize=8.5, color=color)
        ax_cam.axis("off")

    cam_engine.remove_hooks()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    project_dir = Path(__file__).resolve().parent
    results_dir = project_dir / "results"
    local_ckpt = project_dir / "checkpoints" / "resnet18_best.pth"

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

    model = ResNet18CIFAR(num_classes=10).to(device)
    params = count_parameters(model)

    use_existing = (not args.force_train) and args.checkpoint.exists()
    if use_existing:
        print(f"Loading checkpoint: {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        history = {}
        train_sec = 0.0
        ckpt_source = str(args.checkpoint.name)
    else:
        print(f"Checkpoint not found or --force-train set; training ResNet-18 on {get_device_name(device)}")
        history, train_sec = train_fallback(
            model, train_loader, test_loader, args, device, local_ckpt, results_dir
        )
        ckpt_source = "checkpoints/resnet18_best.pth (trained locally)"

    y_true, y_pred = collect_predictions(model, test_loader, device)
    overall_acc = round(float((y_true == y_pred).mean() * 100.0), 2)
    cm, cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=10)

    per_class_acc = {
        CIFAR10_CLASSES[i]: round(float(cm_norm[i, i] * 100.0), 2)
        for i in range(10)
    }

    confused_pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true": CIFAR10_CLASSES[i],
                    "pred": CIFAR10_CLASSES[j],
                    "count": int(cm[i, j]),
                    "rate_pct": round(float(cm_norm[i, j] * 100.0), 2),
                })
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)
    top_confused = confused_pairs[:5]

    plot_confusion_matrix(cm_norm, CIFAR10_CLASSES, results_dir / "confusion_matrix.png")
    sample_ids = select_gradcam_indices(y_true, y_pred, num_correct=6, num_wrong=2)
    plot_gradcam_grid(model, test_ds, sample_ids, device, results_dir / "gradcam_grid.png")

    latency_ms = measure_inference_ms(model, (1, 3, 32, 32), device, warmup=20, runs=100)

    metrics = {
        "project": "08_gradcam_and_confusion_analysis",
        "model": "ResNet-18 (Grad-CAM Analysis)",
        "dataset": "CIFAR-10",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": get_device_name(device),
        "torch_version": torch.__version__,
        "checkpoint_source": ckpt_source,
        "parameters": params,
        "best_test_acc": overall_acc,
        "training_time_sec": train_sec,
        "inference_latency_ms": latency_ms,
        "per_class_acc": per_class_acc,
        "top_confused_pairs": top_confused,
        "history": history,
    }
    save_metrics(metrics, results_dir / "metrics.json")

    print(f"\nResNet-18 Test Acc: {overall_acc:.2f}% | Latency: {latency_ms:.4f} ms")
    if top_confused:
        print("Top confused pairs:")
        for item in top_confused:
            print(f"  {item['true']} -> {item['pred']}: {item['count']} ({item['rate_pct']:.1f}%)")


if __name__ == "__main__":
    main()
