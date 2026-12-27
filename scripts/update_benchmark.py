"""Collect metrics.json across all projects and generate a benchmark summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]


def collect_metrics() -> list[dict]:
    records = []
    for path in sorted(REPO_ROOT.glob("[0-9][0-9]_*/results/*metrics.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data["_metrics_path"] = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
        records.append(data)
    return records


def get_primary_metric(r: dict) -> tuple[str, float | None, str]:
    """Extract primary metric name, numeric value, and formatted label."""
    if "primary_metric_value" in r:
        name = r.get("primary_metric_name", "Metric")
        val = float(r["primary_metric_value"])
        unit = r.get("primary_metric_unit", "")
        return name, val, f"{val:.2f}{unit} {name}".strip()
    if "best_test_acc" in r:
        val = float(r["best_test_acc"])
        return "Acc", val, f"{val:.2f}% Acc"
    if "best_miou" in r:
        val = float(r["best_miou"])
        return "mIoU", val, f"{val:.2f}% mIoU"
    if "best_map" in r:
        val = float(r["best_map"])
        return "mAP", val, f"{val:.2f}% mAP"
    return "Metric", None, "N/A"


def format_markdown_table(records: list[dict]) -> str:
    lines = [
        "| Project | Model | Dataset | Params | Primary Metric | Train Time | Latency (1 img) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in records:
        params = r.get("parameters", {}).get("total", 0)
        _, _, metric_str = get_primary_metric(r)
        train_sec = r.get("training_time_sec")
        lat_ms = r.get("inference_latency_ms")
        time_str = f"{float(train_sec):.1f}s" if train_sec is not None else "-"
        lat_str = f"{float(lat_ms):.3f} ms" if lat_ms is not None else "-"
        lines.append(
            f"| `{r['project']}` | {r.get('model', '-')} | {r.get('dataset', '-')} | "
            f"{params:,} | **{metric_str}** | {time_str} | {lat_str} |"
        )
    return "\n".join(lines)


def plot_benchmark(records: list[dict], out_path: Path) -> None:
    cls_records = [r for r in records if "best_test_acc" in r]
    if not cls_records:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['project']}\n({r['dataset']})" for r in cls_records]
    accs = [float(r["best_test_acc"]) for r in cls_records]
    params_k = [r.get("parameters", {}).get("total", 0) / 1000.0 for r in cls_records]

    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(cls_records) * 2.8), 4.8), dpi=140)
    bars0 = axes[0].bar(labels, accs, color="#2563eb", alpha=0.88, width=0.58)
    axes[0].set_title("Classification Best Test Accuracy (%)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 108)
    axes[0].tick_params(axis="x", labelsize=8.5, labelrotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars0, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontsize=9)

    bars1 = axes[1].bar(labels, params_k, color="#0d9488", alpha=0.88, width=0.58)
    axes[1].set_title("Model Parameters (K)")
    axes[1].set_ylabel("Parameters (Thousands)")
    max_p = max(params_k) if params_k else 1.0
    axes[1].set_ylim(0, max_p * 1.16)
    axes[1].tick_params(axis="x", labelsize=8.5, labelrotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, params_k):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max_p * 0.025, f"{val:.1f}K", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    records = collect_metrics()
    if not records:
        print("No metrics.json files found yet.")
        return
    table = format_markdown_table(records)
    print(table)
    plot_benchmark(records, REPO_ROOT / "assets" / "benchmark_overview.png")
    print(f"\nSaved benchmark overview chart to {REPO_ROOT / 'assets' / 'benchmark_overview.png'}")


if __name__ == "__main__":
    main()
