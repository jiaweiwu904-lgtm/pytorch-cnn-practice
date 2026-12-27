"""Common training, evaluation, benchmarking, and visualization helpers."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_name(device: torch.device) -> str:
    """Return a human-readable compute device description."""
    if device.type == "cuda":
        return f"{torch.cuda.get_device_name(device)} (CUDA {torch.version.cuda})"
    return "CPU"


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters in a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy_percent)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate a model on a validation/test DataLoader."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def measure_inference_ms(
    model: nn.Module,
    input_shape: Sequence[int],
    device: torch.device,
    warmup: int = 20,
    runs: int = 100,
) -> float:
    """Measure average forward latency in milliseconds for the given input shape."""
    model.eval()
    dummy = torch.randn(*input_shape, device=device)

    for _ in range(warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / runs
    return round(elapsed_ms, 4)


def plot_training_curves(
    history: dict[str, list[float]],
    save_path: str | Path,
    title: str,
) -> None:
    """Plot train/test loss and accuracy curves and save to PNG."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)

    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, history["test_loss"], marker="s", linewidth=2, label="Test Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], marker="o", linewidth=2, label="Train Acc")
    axes[1].plot(epochs, history["test_acc"], marker="s", linewidth=2, label="Test Acc")
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_sample_predictions(
    model: nn.Module,
    dataset: Dataset,
    class_names: Sequence[str],
    device: torch.device,
    save_path: str | Path,
    title: str,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    num_samples: int = 16,
) -> None:
    """Plot a 4x4 grid of test samples with ground-truth vs predicted labels."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    rows = 4
    cols = 4
    num_samples = min(num_samples, rows * cols, len(dataset))

    fig, axes = plt.subplots(rows, cols, figsize=(8.5, 8.5), dpi=130)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    mean_t = torch.tensor(mean).view(-1, 1, 1) if mean is not None else None
    std_t = torch.tensor(std).view(-1, 1, 1) if std is not None else None

    for idx, ax in enumerate(axes.flat):
        if idx >= num_samples:
            ax.axis("off")
            continue

        img, target = dataset[idx]
        logits = model(img.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        pred_idx = pred.item()
        conf_val = conf.item() * 100.0

        vis = img.detach().cpu().clone()
        if mean_t is not None and std_t is not None:
            vis = vis * std_t + mean_t
        vis = vis.clamp(0.0, 1.0)

        if vis.shape[0] == 1:
            ax.imshow(vis.squeeze(0).numpy(), cmap="gray")
        else:
            ax.imshow(vis.permute(1, 2, 0).numpy())

        is_correct = pred_idx == target
        color = "#1b7f3a" if is_correct else "#c62828"
        ax.set_title(
            f"P: {class_names[pred_idx]} ({conf_val:.0f}%)\nT: {class_names[target]}",
            fontsize=8.5,
            color=color,
        )
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_metrics(metrics: dict[str, Any], save_path: str | Path) -> None:
    """Write structured experiment metrics to a JSON file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
