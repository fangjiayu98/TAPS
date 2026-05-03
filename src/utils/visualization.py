"""
Visualization utilities for TAPS-VLM.

Generates figures for:
- Token decision visualization (Keep/Merge/Prune heatmaps)
- Task complexity distribution
- Ablation study results
- Attention pattern comparison
"""

import os
import numpy as np
import torch
from typing import Optional, Dict, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)


def _ensure_matplotlib():
    """Import matplotlib with non-interactive backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def visualize_token_decisions(
    decisions: torch.Tensor,
    image: Optional[np.ndarray] = None,
    grid_size: Tuple[int, int] = (24, 24),
    save_path: Optional[str] = None,
    title: str = "Token Decisions",
):
    """
    Visualize token pruning/merging/keeping decisions as a heatmap.

    Args:
        decisions: Token decisions [M] (0=Prune, 1=Merge, 2=Keep)
        image: Optional original image for overlay
        grid_size: Grid size for visualization (H, W)
        save_path: Path to save figure
        title: Figure title
    """
    plt = _ensure_matplotlib()

    decisions_np = decisions.cpu().numpy() if torch.is_tensor(decisions) else decisions
    h, w = grid_size
    decision_map = decisions_np[:h*w].reshape(h, w)

    # Color map: Prune=red, Merge=yellow, Keep=green
    cmap_data = np.zeros((h, w, 3))
    cmap_data[decision_map == 0] = [1.0, 0.2, 0.2]  # Red: Prune
    cmap_data[decision_map == 1] = [1.0, 0.9, 0.2]  # Yellow: Merge
    cmap_data[decision_map == 2] = [0.2, 0.8, 0.2]  # Green: Keep

    fig, axes = plt.subplots(1, 2 if image is not None else 1, figsize=(10, 5))

    if image is not None:
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis("off")
        ax = axes[1]
    else:
        ax = axes if not hasattr(axes, '__len__') else axes[0]

    ax.imshow(cmap_data)
    ax.set_title(title)
    ax.axis("off")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="green", label="Keep"),
        Patch(facecolor="yellow", label="Merge"),
        Patch(facecolor="red", label="Prune"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    # Stats
    total = len(decisions_np)
    keep_pct = (decisions_np == 2).sum() / total * 100
    merge_pct = (decisions_np == 1).sum() / total * 100
    prune_pct = (decisions_np == 0).sum() / total * 100
    ax.set_xlabel(f"Keep: {keep_pct:.1f}% | Merge: {merge_pct:.1f}% | Prune: {prune_pct:.1f}%")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_complexity_distribution(
    complexities: List[float],
    prompts: Optional[List[str]] = None,
    save_path: Optional[str] = None,
):
    """
    Visualize TCP complexity prediction distribution.

    Shows distribution of predicted complexity scores across different
    task types (Innovation 1 validation).
    """
    plt = _ensure_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 6))

    # Histogram
    ax.hist(complexities, bins=50, color="steelblue", alpha=0.7, edgecolor="white")
    ax.set_xlabel("Predicted Complexity Score", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Task Complexity Distribution (TCP)", fontsize=14)
    ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.5, label="Threshold")
    ax.legend()

    # Add statistics
    mean_c = np.mean(complexities)
    std_c = np.std(complexities)
    ax.text(
        0.02, 0.95, f"Mean: {mean_c:.3f}\nStd: {std_c:.3f}",
        transform=ax.transAxes, fontsize=10,
        verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_ablation_results(
    results: Dict[str, Dict[str, float]],
    metric: str = "accuracy",
    save_path: Optional[str] = None,
):
    """
    Plot ablation study results as a grouped bar chart.

    Args:
        results: Dict of config_name -> {benchmark -> metric_value}
        metric: Metric name to plot
        save_path: Path to save figure
    """
    plt = _ensure_matplotlib()

    configs = list(results.keys())
    benchmarks = list(next(iter(results.values())).keys())

    x = np.arange(len(benchmarks))
    width = 0.8 / len(configs)

    fig, ax = plt.subplots(figsize=(14, 7))

    colors = plt.cm.Set2(np.linspace(0, 1, len(configs)))

    for i, config in enumerate(configs):
        values = [results[config].get(b, 0) for b in benchmarks]
        ax.bar(x + i * width, values, width, label=config, color=colors[i])

    ax.set_xlabel("Benchmark", fontsize=12)
    ax.set_ylabel(metric.capitalize(), fontsize=12)
    ax.set_title("Ablation Study Results", fontsize=14)
    ax.set_xticks(x + width * len(configs) / 2)
    ax.set_xticklabels(benchmarks, rotation=45, ha="right")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_attention_comparison(
    attentions: Dict[str, torch.Tensor],
    grid_size: Tuple[int, int] = (24, 24),
    prompt: str = "",
    save_path: Optional[str] = None,
):
    """
    Compare attention patterns from different methods.

    Used for Innovation 2 validation (Deep Semantic Guide).

    Args:
        attentions: Dict of method_name -> attention [M]
        grid_size: Visualization grid size
        prompt: Text prompt for title
        save_path: Save path
    """
    plt = _ensure_matplotlib()

    n_methods = len(attentions)
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 5))

    if n_methods == 1:
        axes = [axes]

    h, w = grid_size
    for i, (method, attn) in enumerate(attentions.items()):
        attn_np = attn.cpu().numpy() if torch.is_tensor(attn) else attn
        attn_map = attn_np[:h*w].reshape(h, w)

        axes[i].imshow(attn_map, cmap="hot")
        axes[i].set_title(method, fontsize=11)
        axes[i].axis("off")

    if prompt:
        fig.suptitle(f'Q: "{prompt}"', fontsize=12, y=1.02)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_compression_vs_accuracy(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """
    Plot compression ratio vs accuracy trade-off curve.

    Shows the Pareto frontier of different methods.
    """
    plt = _ensure_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 7))

    markers = ["o", "s", "^", "D", "v", "P", "*"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for i, (method, data) in enumerate(results.items()):
        compression = data.get("compression_ratio", 0)
        accuracy = data.get("accuracy", 0)
        ax.scatter(
            compression, accuracy,
            marker=markers[i % len(markers)],
            color=colors[i],
            s=150,
            label=method,
            zorder=5,
        )

    ax.set_xlabel("Compression Ratio (%)", fontsize=12)
    ax.set_ylabel("Relative Accuracy (%)", fontsize=12)
    ax.set_title("Compression vs. Accuracy Trade-off", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
