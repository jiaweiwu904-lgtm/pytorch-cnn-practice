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


def format_markdown_table(records: list[dict]) -> str:
    lines = [
        "| Project | Model | Dataset | Params | Best Test Acc | Train Time | Latency (1 img) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in records:
        params = r.get("parameters", {}).get("total", 0)
        lines.append(
            f"| `{r['project']}` | {r['model']} | {r['dataset']} | "
            f"{params:,} | **{r['best_test_acc']:.2f}%** | "
            f"{r['training_time_sec']:.1f}s | {r['inference_latency_ms']:.3f} ms |"
        )
    return "\n".join(lines)


def plot_benchmark(records: list[dict], out_path: Path) -> None:
    if not records:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['project']}\n({r['dataset']})" for r in records]
    accs = [r["best_test_acc"] for r in records]
    params_k = [r["parameters"]["total"] / 1000.0 for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(records) * 2.8), 4.8), dpi=140)
    bars0 = axes[0].bar(labels, accs, color="#2563eb", alpha=0.88, width=0.58)
    axes[0].set_title("Best Test Accuracy (%)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 108)
    axes[0].tick_params(axis="x", labelsize=8.5, labelrotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars0, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontsize=9)

    bars1 = axes[1].bar(labels, params_k, color="#0d9488", alpha=0.88, width=0.58)
    axes[1].set_title("Model Parameters (K)")
    axes[1].set_ylabel("Parameters (Thousands)")
    axes[1].set_ylim(0, max(params_k) * 1.16)
    axes[1].tick_params(axis="x", labelsize=8.5, labelrotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, params_k):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(params_k) * 0.025, f"{val:.1f}K", ha="center", fontsize=9)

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
