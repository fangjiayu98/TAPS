#!/usr/bin/env python3
"""
Enhanced Token Pruning Visualization for TAPS-VLM Paper.

Generates publication-quality figures illustrating:
  1. Attention maps before/after pruning (4-panel per sample)
  2. Cross-task pruning pattern comparison (POPE / TextVQA / ScienceQA / MMBench)
  3. Pruned region analysis with foreground/background statistics
  4. Progressive pruning visualization across layers

Designed for two-column paper layout (~3.5 inches per column).
All outputs at 300 DPI in PDF + PNG.

Usage:
    python run_enhanced_visualization.py [--num_samples 4] [--device cuda]

NOTE: This script loads the full LLaVA-1.5-7B model on GPU.
      Do NOT run while another GPU-heavy job is active.
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project imports (add project root to path)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    VisualTokenCompressor,
    keyword_predict_complexity,
    compute_importance_from_attention,
    complexity_to_schedule,
    ProgressivePruner,
)

# ---------------------------------------------------------------------------
# Publication-quality matplotlib configuration
# ---------------------------------------------------------------------------
RCPARAMS = {
    "font.size": 12,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.5,
    "image.cmap": "viridis",
}
plt.rcParams.update(RCPARAMS)

# Colorblind-friendly palette (Wong, 2011 -- Nature Methods)
CB_BLUE = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN = "#009E73"
CB_RED = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_YELLOW = "#F0E442"
CB_SKYBLUE = "#56B4E9"
CB_BLACK = "#000000"

# Token decision colors (colorblind-friendly)
COLOR_KEEP = CB_GREEN      # kept tokens
COLOR_MERGE = CB_YELLOW    # merged tokens
COLOR_PRUNE = CB_RED       # pruned tokens

GRID_SIZE = 24  # 24x24 = 576 visual tokens for LLaVA-1.5

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "enhanced_visualizations"


# ===================================================================
# Utility helpers
# ===================================================================

def save_figure(fig: plt.Figure, name: str, output_dir: Path = OUTPUT_DIR):
    """Save figure in both PDF and PNG formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{name}.pdf"
    png_path = output_dir / f"{name}.png"
    fig.savefig(str(pdf_path), format="pdf")
    fig.savefig(str(png_path), format="png")
    logger.info(f"  Saved: {pdf_path.name}, {png_path.name}")
    plt.close(fig)


def importance_to_heatmap(importance: np.ndarray, grid_size: int = GRID_SIZE) -> np.ndarray:
    """Reshape a flat importance vector [V] to a 2D grid [H, W].

    Args:
        importance: 1D array of length V (e.g., 576).
        grid_size: Spatial grid dimension (24 for LLaVA-1.5).

    Returns:
        2D numpy array of shape (grid_size, grid_size).
    """
    V = importance.shape[0]
    expected = grid_size * grid_size
    if V < expected:
        # Pad with zeros for pruned tokens
        padded = np.zeros(expected)
        padded[:V] = importance
        importance = padded
    elif V > expected:
        importance = importance[:expected]
    return importance.reshape(grid_size, grid_size)


def upscale_heatmap(heatmap: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Upscale a heatmap to match the original image size using bilinear interpolation.

    Args:
        heatmap: 2D array (H, W).
        target_size: (height, width) of target.

    Returns:
        Upscaled 2D array.
    """
    from PIL import Image as PILImage
    h, w = heatmap.shape
    # Normalize to 0-255 for PIL
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        normalized = ((heatmap - hmin) / (hmax - hmin) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(heatmap, dtype=np.uint8)
    pil_img = PILImage.fromarray(normalized, mode="L")
    resized = pil_img.resize((target_size[1], target_size[0]), PILImage.BILINEAR)
    result = np.array(resized).astype(np.float64)
    # Restore original scale
    if hmax - hmin > 1e-8:
        result = result / 255.0 * (hmax - hmin) + hmin
    return result


def decision_grid(
    importance: np.ndarray,
    keep_count: int,
    merge_count: int,
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """Create a decision grid: 0=prune, 1=merge, 2=keep.

    Tokens are ranked by importance; the top `keep_count` are kept,
    the next `merge_count` are merged, the rest are pruned.

    Args:
        importance: 1D importance scores [V].
        keep_count: number of tokens to keep.
        merge_count: number of tokens to merge.
        grid_size: spatial grid dimension.

    Returns:
        2D int array (grid_size, grid_size) with values in {0, 1, 2}.
    """
    V = importance.shape[0]
    expected = grid_size * grid_size
    decisions = np.zeros(expected, dtype=np.int32)  # default: prune

    sorted_idx = np.argsort(importance)[::-1]

    # Map back only for existing tokens
    actual_tokens = min(V, expected)
    for rank, idx in enumerate(sorted_idx[:actual_tokens]):
        if idx >= expected:
            continue
        if rank < keep_count:
            decisions[idx] = 2  # keep
        elif rank < keep_count + merge_count:
            decisions[idx] = 1  # merge
        # else: stays 0 (prune)

    return decisions.reshape(grid_size, grid_size)


def create_decision_colormap():
    """Create a discrete colormap for token decisions (prune/merge/keep)."""
    colors = [COLOR_PRUNE, COLOR_MERGE, COLOR_KEEP]
    cmap = ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


# ===================================================================
# Data loaders (lightweight, reused from existing eval scripts)
# ===================================================================

def load_pope_samples(data_dir: str, num_samples: int = 8) -> List[Dict]:
    """Load a small set of POPE samples for visualization."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
    samples = []
    for item in ds["test"]:
        if len(samples) >= num_samples:
            break
        samples.append({
            "question": item["question"],
            "answer": item["answer"],
            "image": item["image"],
            "task_type": "pope",
        })
    logger.info(f"Loaded {len(samples)} POPE samples for visualization")
    return samples


def load_textvqa_samples(data_dir: str, num_samples: int = 4) -> List[Dict]:
    """Load a small set of TextVQA samples."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
    split = "validation" if "validation" in ds else list(ds.keys())[0]
    samples = []
    for item in ds[split]:
        if len(samples) >= num_samples:
            break
        samples.append({
            "question": item["question"],
            "answer": item.get("answers", item.get("answer", "")),
            "image": item["image"],
            "task_type": "textvqa",
        })
    logger.info(f"Loaded {len(samples)} TextVQA samples for visualization")
    return samples


def load_mmbench_samples(data_dir: str, num_samples: int = 4) -> List[Dict]:
    """Load a small set of MMBench samples."""
    from datasets import load_dataset
    try:
        ds = load_dataset("lmms-lab/MMBench", "en",
                          cache_dir=os.path.join(data_dir, "mmbench"))
    except Exception:
        ds = load_dataset("lmms-lab/MMBench",
                          cache_dir=os.path.join(data_dir, "mmbench"))
    split = "dev" if "dev" in ds else list(ds.keys())[0]
    samples = []
    for item in ds[split]:
        if len(samples) >= num_samples:
            break
        choices = []
        for letter in ["A", "B", "C", "D"]:
            val = item.get(letter, None)
            if val is not None and str(val).strip() and str(val).strip() != "nan":
                choices.append(str(val).strip())
        q = item.get("question", "")
        if choices:
            choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
            q = f"{q}\n{choice_str}\nAnswer with the option letter."
        samples.append({
            "question": q,
            "answer": str(item.get("answer", "")).strip(),
            "image": item["image"],
            "task_type": "mmbench",
        })
    logger.info(f"Loaded {len(samples)} MMBench samples for visualization")
    return samples


def load_scienceqa_samples(data_dir: str, num_samples: int = 4) -> List[Dict]:
    """Load a small set of ScienceQA samples (image-only subset)."""
    from datasets import load_dataset
    ds = load_dataset("derek-thomas/ScienceQA",
                      cache_dir=os.path.join(data_dir, "scienceqa"))
    split = "test" if "test" in ds else list(ds.keys())[0]
    samples = []
    for item in ds[split]:
        if item.get("image") is None:
            continue
        if len(samples) >= num_samples:
            break
        choices = item.get("choices", [])
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
        q = item["question"] + "\n" + opts
        ans = chr(65 + item["answer"]) if isinstance(item["answer"], int) else item["answer"]
        samples.append({
            "question": q,
            "answer": ans,
            "image": item["image"],
            "task_type": "scienceqa",
        })
    logger.info(f"Loaded {len(samples)} ScienceQA samples for visualization")
    return samples


# ===================================================================
# Core extraction: run model and collect attention / pruning info
# ===================================================================

@torch.no_grad()
def extract_attention_and_pruning(
    model: LLaVATAPSModel,
    image: Image.Image,
    question: str,
) -> Dict[str, Any]:
    """Run the model on a single sample and extract visualization data.

    Performs TWO inference passes:
      1. Full forward (output_attentions=True) for attention maps.
      2. Progressive pruning (generate_with_compression) for pruning decisions.

    Returns dict with:
        - pre_importance: [V] importance scores from full attention (before pruning)
        - post_importance: [V'] importance scores after pruning
        - decisions_grid: [24, 24] int array {0=prune, 1=merge, 2=keep}
        - schedule: dict layer->keep_count
        - complexity: float
        - layer_token_counts: dict layer->seq_len
        - pruning_details: per-layer pruning stats
        - keep_count, merge_count, prune_count
        - v_start, v_end: visual token range
        - image_size: (H, W)
    """
    # ------- Pass 1: full forward for pre-pruning attention -------
    inputs = model._prepare_inputs(image, question)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    outputs = model.model(
        **inputs,
        output_attentions=True,
        output_hidden_states=True,
        return_dict=True,
    )
    attentions = outputs.attentions   # tuple of [B, H, S, S]
    hidden_states_all = outputs.hidden_states  # tuple of [B, S, D]

    # Compute pre-pruning importance from the attention layers
    # Use the VisualTokenCompressor method for consistency
    pre_importance = VisualTokenCompressor.compute_importance_from_attention(
        attentions, v_start, v_end,
        use_deep_guide=True, num_layers=4,
        early_layer=2, deep_layer=18,
    )  # [B, V]
    pre_importance_np = pre_importance[0].cpu().float().numpy()

    # Complexity prediction
    complexity = keyword_predict_complexity(question)

    # Compute adaptive budget (for decision visualization)
    keep_count, merge_count, prune_count = VisualTokenCompressor.compute_adaptive_budget(
        complexity, num_visual,
    )

    # Build decision grid based on importance ranking
    decisions = decision_grid(pre_importance_np, keep_count, merge_count, GRID_SIZE)

    # ------- Pass 2: progressive pruning for layer-wise stats -------
    result = model.generate_with_compression(
        image, question, use_progressive=True, max_new_tokens=32,
    )

    schedule = result.get("schedule", {})
    pruning_details = result.get("pruning_details", {})
    layer_token_counts = {}
    if "flops_stats" in result:
        # Reconstruct approximate layer token counts from the schedule
        num_layers = 32
        current_visual = num_visual
        for layer_idx in range(num_layers):
            total_seq = v_start + current_visual + (inputs["input_ids"].shape[1] - v_end)
            layer_token_counts[layer_idx] = total_seq
            if layer_idx in schedule:
                current_visual = schedule[layer_idx]

    # Post-pruning importance: use attentions from a deep layer restricted to kept tokens
    # For visualization, we approximate by masking pruned tokens in the original importance
    sorted_idx = np.argsort(pre_importance_np)[::-1]
    post_mask = np.zeros(num_visual, dtype=bool)
    final_keep = result.get("kept_tokens", keep_count)
    for idx in sorted_idx[:final_keep]:
        post_mask[idx] = True
    post_importance_np = np.where(post_mask, pre_importance_np, 0.0)

    # Collect all attention maps for layer-wise visualization (keep only needed layers)
    # Store mean cross-modal attention per layer (text->visual) as lightweight summary
    layer_cross_attn = {}
    sample_layers = sorted(set([0, 2, 8, 12, 16, 18, 24, 26, 31]) & set(range(len(attentions))))
    for li in sample_layers:
        attn = attentions[li]  # [B, H, S, S]
        text_start = v_end
        S = attn.shape[-1]
        if text_start < S:
            t2v = attn[0, :, text_start:, v_start:v_end].mean(dim=(0, 1))  # [V]
            layer_cross_attn[li] = t2v.cpu().float().numpy()

    return {
        "pre_importance": pre_importance_np,
        "post_importance": post_importance_np,
        "decisions_grid": decisions,
        "complexity": complexity,
        "schedule": schedule,
        "pruning_details": pruning_details,
        "layer_token_counts": layer_token_counts,
        "keep_count": keep_count,
        "merge_count": merge_count,
        "prune_count": prune_count,
        "kept_tokens_final": result.get("kept_tokens", keep_count),
        "v_start": v_start,
        "v_end": v_end,
        "num_visual": num_visual,
        "image_size": image.size,  # (W, H)
        "layer_cross_attn": layer_cross_attn,
        "answer": result.get("answer", ""),
        "compression_ratio": result.get("compression_ratio", 0.0),
    }


# ===================================================================
# Figure 1: Attention Map Before/After Pruning (4-panel)
# ===================================================================

def fig1_attention_before_after(
    image: Image.Image,
    question: str,
    vis_data: Dict[str, Any],
    sample_idx: int = 0,
    output_dir: Path = OUTPUT_DIR,
):
    """Generate a 4-panel figure for one sample:
       Original Image | Importance Heatmap | Token Decisions | Post-pruning Attention

    Sized for full-width two-column layout (7 inches wide).
    """
    img_np = np.array(image.convert("RGB"))
    H_img, W_img = img_np.shape[:2]

    pre_imp = vis_data["pre_importance"]
    post_imp = vis_data["post_importance"]
    dec_grid = vis_data["decisions_grid"]
    complexity = vis_data["complexity"]
    keep_count = vis_data["keep_count"]
    merge_count = vis_data["merge_count"]
    kept_final = vis_data["kept_tokens_final"]

    # Build heatmaps
    pre_heatmap = importance_to_heatmap(pre_imp, GRID_SIZE)
    pre_upscaled = upscale_heatmap(pre_heatmap, (H_img, W_img))

    post_heatmap = importance_to_heatmap(post_imp, GRID_SIZE)
    post_upscaled = upscale_heatmap(post_heatmap, (H_img, W_img))

    # Create figure: 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    # Panel (a): Original image
    ax = axes[0]
    ax.imshow(img_np)
    ax.set_title("(a) Original Image", fontsize=13)
    ax.axis("off")
    # Truncate long questions for display
    q_display = question[:60] + "..." if len(question) > 60 else question
    ax.text(
        0.5, -0.08, f"Q: {q_display}",
        transform=ax.transAxes, fontsize=7, ha="center", va="top",
        style="italic", wrap=True,
    )

    # Panel (b): Pre-pruning importance heatmap overlaid on image
    ax = axes[1]
    ax.imshow(img_np, alpha=0.4)
    im = ax.imshow(pre_upscaled, cmap="viridis", alpha=0.7, interpolation="bilinear")
    ax.set_title("(b) Importance Heatmap", fontsize=13)
    ax.axis("off")
    # Colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.04)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Importance", fontsize=9)

    # Panel (c): Token decisions overlay
    ax = axes[2]
    ax.imshow(img_np, alpha=0.35)
    cmap_dec, norm_dec = create_decision_colormap()
    # Upscale decision grid to image size (nearest-neighbor to preserve sharp boundaries)
    from PIL import Image as PILImage
    dec_pil = PILImage.fromarray(dec_grid.astype(np.uint8), mode="L")
    dec_upscaled = np.array(dec_pil.resize((W_img, H_img), PILImage.NEAREST))
    ax.imshow(dec_upscaled, cmap=cmap_dec, norm=norm_dec, alpha=0.65, interpolation="nearest")
    ax.set_title("(c) Token Decisions", fontsize=13)
    ax.axis("off")
    # Legend
    legend_patches = [
        mpatches.Patch(color=COLOR_KEEP, label=f"Keep ({keep_count})"),
        mpatches.Patch(color=COLOR_MERGE, label=f"Merge ({merge_count})"),
        mpatches.Patch(color=COLOR_PRUNE, label=f"Prune ({vis_data['prune_count']})"),
    ]
    ax.legend(
        handles=legend_patches, loc="lower center",
        bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7,
        frameon=True, fancybox=True, framealpha=0.85,
    )

    # Panel (d): Post-pruning attention (only kept tokens have nonzero importance)
    ax = axes[3]
    ax.imshow(img_np, alpha=0.4)
    im2 = ax.imshow(post_upscaled, cmap="inferno", alpha=0.7, interpolation="bilinear")
    ax.set_title("(d) Post-pruning Attention", fontsize=13)
    ax.axis("off")
    divider2 = make_axes_locatable(ax)
    cax2 = divider2.append_axes("right", size="5%", pad=0.04)
    cbar2 = fig.colorbar(im2, cax=cax2)
    cbar2.ax.tick_params(labelsize=8)
    cbar2.set_label("Attention", fontsize=9)

    # Super-title with metadata
    fig.suptitle(
        f"Token Pruning Visualization  |  "
        f"Complexity={complexity:.2f}  |  "
        f"Kept={kept_final}/576  |  "
        f"Compression={vis_data['compression_ratio']:.1%}",
        fontsize=12, y=1.02,
    )

    fig.tight_layout()
    save_figure(fig, f"fig1_attention_before_after_sample{sample_idx}", output_dir)


# ===================================================================
# Figure 2: Cross-Task Pruning Pattern Comparison
# ===================================================================

def fig2_cross_task_pruning_patterns(
    task_vis_data: Dict[str, List[Dict[str, Any]]],
    output_dir: Path = OUTPUT_DIR,
):
    """Show average pruning patterns across task types.

    Layout: 2 rows x 4 columns grid
        Row 1: Average importance heatmap per task type
        Row 2: Average decision mask per task type
    Plus a summary bar chart for keep ratios.

    Args:
        task_vis_data: dict mapping task_type -> list of vis_data dicts
    """
    task_order = ["pope", "textvqa", "scienceqa", "mmbench"]
    task_labels = {
        "pope": "POPE\n(Binary)",
        "textvqa": "TextVQA\n(OCR)",
        "scienceqa": "ScienceQA\n(Reasoning)",
        "mmbench": "MMBench\n(Multi-choice)",
    }
    available_tasks = [t for t in task_order if t in task_vis_data and len(task_vis_data[t]) > 0]

    if len(available_tasks) == 0:
        logger.warning("No task data available for cross-task comparison.")
        return

    n_tasks = len(available_tasks)

    # Compute averages per task
    avg_importance = {}
    avg_decisions = {}
    avg_complexity = {}
    avg_keep_ratio = {}

    for task in available_tasks:
        data_list = task_vis_data[task]
        imp_maps = []
        dec_maps = []
        complexities = []
        keep_ratios = []

        for vd in data_list:
            imp_maps.append(importance_to_heatmap(vd["pre_importance"], GRID_SIZE))
            dec_maps.append(vd["decisions_grid"].astype(np.float64))
            complexities.append(vd["complexity"])
            kr = vd["kept_tokens_final"] / max(vd["num_visual"], 1)
            keep_ratios.append(kr)

        avg_importance[task] = np.mean(imp_maps, axis=0)
        avg_decisions[task] = np.mean(dec_maps, axis=0)
        avg_complexity[task] = np.mean(complexities)
        avg_keep_ratio[task] = np.mean(keep_ratios)

    # Figure: 3 rows x n_tasks columns
    # Row 0: avg importance, Row 1: avg decision mask, Row 2: summary stats
    fig = plt.figure(figsize=(3.5 * n_tasks, 9.5))
    gs = gridspec.GridSpec(
        3, n_tasks,
        height_ratios=[1, 1, 0.5],
        hspace=0.35, wspace=0.25,
    )

    # Row 0: importance heatmaps
    for col, task in enumerate(available_tasks):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(avg_importance[task], cmap="viridis", interpolation="bilinear")
        ax.set_title(task_labels.get(task, task), fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Avg Importance", fontsize=12)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.04)
        fig.colorbar(im, cax=cax).ax.tick_params(labelsize=8)

    # Row 1: decision masks (average = continuous 0-2)
    for col, task in enumerate(available_tasks):
        ax = fig.add_subplot(gs[1, col])
        # Show as continuous colormap where 0=prune(red), 2=keep(green)
        dec_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "dec", [COLOR_PRUNE, COLOR_MERGE, COLOR_KEEP], N=256
        )
        im = ax.imshow(avg_decisions[task], cmap=dec_cmap, vmin=0, vmax=2,
                        interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Avg Decisions", fontsize=12)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.04)
        cb = fig.colorbar(im, cax=cax, ticks=[0, 1, 2])
        cb.ax.set_yticklabels(["Prune", "Merge", "Keep"], fontsize=8)

    # Row 2: summary bar chart (complexity and keep ratio side by side)
    ax_summary = fig.add_subplot(gs[2, :])
    x = np.arange(n_tasks)
    width = 0.35

    bars1 = ax_summary.bar(
        x - width / 2,
        [avg_complexity[t] for t in available_tasks],
        width, label="Avg Complexity", color=CB_BLUE, alpha=0.85, edgecolor="white",
    )
    bars2 = ax_summary.bar(
        x + width / 2,
        [avg_keep_ratio[t] for t in available_tasks],
        width, label="Avg Keep Ratio", color=CB_GREEN, alpha=0.85, edgecolor="white",
    )

    # Value labels on bars
    for bar_group in [bars1, bars2]:
        for bar in bar_group:
            height = bar.get_height()
            ax_summary.text(
                bar.get_x() + bar.get_width() / 2.0, height + 0.015,
                f"{height:.2f}", ha="center", va="bottom", fontsize=10,
            )

    ax_summary.set_xticks(x)
    ax_summary.set_xticklabels(
        [task_labels.get(t, t).replace("\n", " ") for t in available_tasks],
        fontsize=11,
    )
    ax_summary.set_ylabel("Score", fontsize=12)
    ax_summary.set_ylim(0, 1.15)
    ax_summary.legend(loc="upper right", fontsize=10)
    ax_summary.set_title("Task-Adaptive Complexity and Keep Ratio", fontsize=13)

    fig.suptitle(
        "Cross-Task Pruning Pattern Comparison",
        fontsize=16, fontweight="bold", y=1.01,
    )

    save_figure(fig, "fig2_cross_task_pruning_patterns", output_dir)


# ===================================================================
# Figure 3: Pruned Region Analysis
# ===================================================================

def fig3_pruned_region_analysis(
    images: List[Image.Image],
    vis_data_list: List[Dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
    max_panels: int = 4,
):
    """Overlay pruning decisions on original images with transparency.

    For each sample:
      - Left: image with token-decision overlay (color-coded regions)
      - Right: bar chart showing prune % by spatial quadrant (center vs edge vs corners)

    Also computes aggregate statistics on which spatial zones are pruned most.
    """
    n = min(len(images), len(vis_data_list), max_panels)
    if n == 0:
        logger.warning("No samples for pruned region analysis.")
        return

    fig, axes = plt.subplots(n, 2, figsize=(7.5, 3.2 * n), gridspec_kw={"width_ratios": [2, 1.2]})
    if n == 1:
        axes = axes.reshape(1, 2)

    # Spatial zones on 24x24 grid
    # Center: rows 8-16, cols 8-16 (64 tokens)
    # Edges (non-corner border): rows 0-3 or 20-23 (minus corners), cols 0-3 or 20-23 (minus corners)
    # Corners: 4x4 blocks at each corner
    # Middle ring: everything else
    def zone_mask(grid_size=GRID_SIZE):
        """Return dict of zone_name -> boolean mask [grid_size, grid_size]."""
        r = np.arange(grid_size)
        rr, cc = np.meshgrid(r, r, indexing="ij")
        center = (rr >= 8) & (rr < 16) & (cc >= 8) & (cc < 16)
        corners = (
            ((rr < 4) & (cc < 4)) |
            ((rr < 4) & (cc >= 20)) |
            ((rr >= 20) & (cc < 4)) |
            ((rr >= 20) & (cc >= 20))
        )
        border = (
            (rr < 4) | (rr >= 20) | (cc < 4) | (cc >= 20)
        ) & ~corners
        middle = ~center & ~border & ~corners
        return {
            "Center": center,
            "Middle Ring": middle,
            "Border": border,
            "Corners": corners,
        }

    zones = zone_mask()
    zone_colors = {
        "Center": CB_BLUE,
        "Middle Ring": CB_SKYBLUE,
        "Border": CB_ORANGE,
        "Corners": CB_RED,
    }
    zone_names = ["Center", "Middle Ring", "Border", "Corners"]

    for i in range(n):
        img_np = np.array(images[i].convert("RGB"))
        H_img, W_img = img_np.shape[:2]
        vd = vis_data_list[i]
        dec_grid = vd["decisions_grid"]  # [24, 24], values 0/1/2

        # --- Left panel: overlay ---
        ax = axes[i, 0]
        ax.imshow(img_np, alpha=0.4)
        cmap_dec, norm_dec = create_decision_colormap()
        from PIL import Image as PILImage
        dec_pil = PILImage.fromarray(dec_grid.astype(np.uint8), mode="L")
        dec_up = np.array(dec_pil.resize((W_img, H_img), PILImage.NEAREST))
        ax.imshow(dec_up, cmap=cmap_dec, norm=norm_dec, alpha=0.6, interpolation="nearest")
        ax.axis("off")
        q_short = vd.get("question_text", "")[:50]
        ax.set_title(f"Sample {i+1}   c={vd['complexity']:.2f}", fontsize=12)

        # --- Right panel: bar chart of prune rate per zone ---
        ax2 = axes[i, 1]
        prune_rates = []
        for zn in zone_names:
            mask = zones[zn]
            zone_vals = dec_grid[mask]
            total = zone_vals.size
            pruned = (zone_vals == 0).sum()
            rate = pruned / max(total, 1)
            prune_rates.append(rate)

        bars = ax2.barh(
            zone_names, prune_rates,
            color=[zone_colors[z] for z in zone_names],
            edgecolor="white", linewidth=0.5,
        )
        for bar, rate in zip(bars, prune_rates):
            ax2.text(
                bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{rate:.0%}", va="center", fontsize=10,
            )
        ax2.set_xlim(0, 1.15)
        ax2.set_xlabel("Prune Rate", fontsize=11)
        ax2.set_title("Prune Rate by Zone", fontsize=12)
        ax2.invert_yaxis()

    # Legend at bottom
    legend_patches = [
        mpatches.Patch(color=COLOR_KEEP, label="Keep"),
        mpatches.Patch(color=COLOR_MERGE, label="Merge"),
        mpatches.Patch(color=COLOR_PRUNE, label="Prune"),
    ]
    fig.legend(
        handles=legend_patches, loc="lower center",
        bbox_to_anchor=(0.35, -0.02), ncol=3, fontsize=11,
        frameon=True, fancybox=True,
    )

    fig.suptitle("Pruned Region Analysis", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "fig3_pruned_region_analysis", output_dir)


# ===================================================================
# Figure 4: Progressive Pruning Visualization
# ===================================================================

def fig4_progressive_pruning(
    vis_data_list: List[Dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
):
    """Visualize token count across layers and which tokens are pruned at each stage.

    Top plot: line chart of visual token count vs layer index (showing the two-stage drop).
    Bottom grid: heatmaps showing which tokens survive at each pruning layer.
    """
    if not vis_data_list:
        logger.warning("No data for progressive pruning visualization.")
        return

    # Collect schedules from all samples for avg/std
    all_schedules = []
    all_complexities = []
    for vd in vis_data_list:
        all_schedules.append(vd["schedule"])
        all_complexities.append(vd["complexity"])

    num_layers = 32  # LLaVA-1.5-7B
    num_visual = 576

    # Build layer-wise token count curves
    curves = []
    for sched in all_schedules:
        counts = []
        current = num_visual
        for layer in range(num_layers):
            counts.append(current)
            if layer in sched:
                current = sched[layer]
        curves.append(counts)
    curves = np.array(curves)  # [N, 32]
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)

    # --- Figure: 2 rows ---
    # Row 0: line chart (token count vs layer)
    # Row 1: grid of token survival heatmaps at key layers for ONE representative sample
    fig = plt.figure(figsize=(8, 7))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1.2], hspace=0.35)

    # --- Top: token count curve ---
    ax_top = fig.add_subplot(gs[0])
    layers = np.arange(num_layers)

    # Plot individual sample curves in light color
    for i, curve in enumerate(curves):
        alpha = 0.2 if len(curves) > 1 else 0.6
        ax_top.plot(layers, curve, color=CB_SKYBLUE, alpha=alpha, linewidth=0.8)

    # Mean +/- std
    ax_top.plot(layers, mean_curve, color=CB_BLUE, linewidth=2.5, label="Mean token count")
    if len(curves) > 1:
        ax_top.fill_between(
            layers, mean_curve - std_curve, mean_curve + std_curve,
            alpha=0.2, color=CB_BLUE,
        )

    # Mark pruning layers
    pruning_layers = set()
    for sched in all_schedules:
        pruning_layers.update(sched.keys())
    for pl in sorted(pruning_layers):
        ax_top.axvline(x=pl, color=CB_RED, linestyle="--", alpha=0.6, linewidth=1.0)
        avg_after = mean_curve[min(pl + 1, num_layers - 1)] if pl + 1 < num_layers else mean_curve[-1]
        ax_top.annotate(
            f"L{pl}\n~{int(avg_after)}t",
            xy=(pl, avg_after), xytext=(pl + 1.5, avg_after + 30),
            fontsize=9, color=CB_RED,
            arrowprops=dict(arrowstyle="->", color=CB_RED, lw=0.8),
        )

    ax_top.set_xlabel("Layer Index", fontsize=14)
    ax_top.set_ylabel("Visual Token Count", fontsize=14)
    ax_top.set_title("Progressive Pruning: Token Count Across Layers", fontsize=14)
    ax_top.set_xlim(-0.5, num_layers - 0.5)
    ax_top.set_ylim(0, num_visual + 40)
    ax_top.legend(loc="upper right", fontsize=10)
    ax_top.grid(True, alpha=0.3)

    # Annotate complexity range
    cmin, cmax = min(all_complexities), max(all_complexities)
    ax_top.text(
        0.02, 0.05,
        f"Complexity range: [{cmin:.2f}, {cmax:.2f}]\nSamples: {len(vis_data_list)}",
        transform=ax_top.transAxes, fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5),
    )

    # --- Bottom: token survival heatmaps at key stages (for first sample) ---
    vd = vis_data_list[0]
    schedule = vd["schedule"]
    pre_imp = vd["pre_importance"]
    num_vis = vd["num_visual"]

    # Determine key display layers: before any pruning, after each pruning stage, final
    stage_layers = sorted(schedule.keys())
    display_stages = ["Initial (L0)"]
    display_masks = []

    # Initial: all alive
    alive_mask = np.ones(num_vis, dtype=bool)
    display_masks.append(alive_mask.copy())

    sorted_idx = np.argsort(pre_imp)[::-1]
    current_keep = num_vis
    for sl in stage_layers:
        target = schedule[sl]
        if target < current_keep:
            # Mark tokens beyond target as pruned
            new_mask = np.zeros(num_vis, dtype=bool)
            for idx in sorted_idx[:target]:
                new_mask[idx] = True
            alive_mask = alive_mask & new_mask
            current_keep = target
        display_stages.append(f"After L{sl} ({current_keep}t)")
        display_masks.append(alive_mask.copy())

    n_stages = len(display_stages)
    gs_bottom = gridspec.GridSpecFromSubplotSpec(1, n_stages, subplot_spec=gs[1], wspace=0.15)

    for col in range(n_stages):
        ax = fig.add_subplot(gs_bottom[col])
        mask = display_masks[col]
        # Build colored grid: 1=alive, 0=pruned
        grid = np.zeros(GRID_SIZE * GRID_SIZE)
        grid[:num_vis] = mask.astype(float)
        grid = grid.reshape(GRID_SIZE, GRID_SIZE)

        # Show alive tokens in green, pruned in red
        alive_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "alive", [COLOR_PRUNE, COLOR_KEEP], N=2,
        )
        ax.imshow(grid, cmap=alive_cmap, vmin=0, vmax=1, interpolation="nearest")
        alive_count = int(mask.sum())
        ax.set_title(display_stages[col], fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, -0.08, f"{alive_count} tokens",
            transform=ax.transAxes, fontsize=9, ha="center",
        )

    fig.suptitle(
        "Progressive Pruning: Layer-wise Token Survival",
        fontsize=15, fontweight="bold", y=1.01,
    )
    save_figure(fig, "fig4_progressive_pruning", output_dir)


# ===================================================================
# Figure 5 (bonus): Layer-wise Cross-Attention Evolution
# ===================================================================

def fig5_layerwise_attention_evolution(
    vis_data: Dict[str, Any],
    output_dir: Path = OUTPUT_DIR,
    sample_idx: int = 0,
):
    """Show how cross-modal attention (text->visual) evolves across layers.

    Grid of heatmaps for sampled layers showing where text attends in the visual grid.
    """
    layer_cross_attn = vis_data.get("layer_cross_attn", {})
    if not layer_cross_attn:
        logger.warning("No layer-wise cross-attention data available.")
        return

    sorted_layers = sorted(layer_cross_attn.keys())
    n_layers = len(sorted_layers)
    if n_layers == 0:
        return

    ncols = min(n_layers, 5)
    nrows = (n_layers + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)

    for idx, layer_idx in enumerate(sorted_layers):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        attn = layer_cross_attn[layer_idx]
        hmap = importance_to_heatmap(attn, GRID_SIZE)
        im = ax.imshow(hmap, cmap="magma", interpolation="bilinear")
        ax.set_title(f"Layer {layer_idx}", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.04)
        fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)

    # Hide unused axes
    for idx in range(len(sorted_layers), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].axis("off")

    fig.suptitle(
        f"Cross-Modal Attention Evolution (Sample {sample_idx})",
        fontsize=15, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, f"fig5_attention_evolution_sample{sample_idx}", output_dir)


# ===================================================================
# Aggregate statistics summary (saved as JSON)
# ===================================================================

def save_aggregate_stats(
    task_vis_data: Dict[str, List[Dict[str, Any]]],
    output_dir: Path = OUTPUT_DIR,
):
    """Save aggregate pruning statistics as JSON for the paper's text/tables."""
    stats = {}
    for task, data_list in task_vis_data.items():
        if not data_list:
            continue
        complexities = [vd["complexity"] for vd in data_list]
        keep_ratios = [vd["kept_tokens_final"] / max(vd["num_visual"], 1) for vd in data_list]
        compression_ratios = [vd["compression_ratio"] for vd in data_list]

        # Spatial zone prune rates
        zones_mask = {}
        r = np.arange(GRID_SIZE)
        rr, cc = np.meshgrid(r, r, indexing="ij")
        zones_mask["center"] = (rr >= 8) & (rr < 16) & (cc >= 8) & (cc < 16)
        zones_mask["border"] = (rr < 4) | (rr >= 20) | (cc < 4) | (cc >= 20)

        center_prune_rates = []
        border_prune_rates = []
        for vd in data_list:
            dec = vd["decisions_grid"]
            center_vals = dec[zones_mask["center"]]
            border_vals = dec[zones_mask["border"]]
            center_prune_rates.append((center_vals == 0).mean())
            border_prune_rates.append((border_vals == 0).mean())

        stats[task] = {
            "num_samples": len(data_list),
            "avg_complexity": float(np.mean(complexities)),
            "std_complexity": float(np.std(complexities)),
            "avg_keep_ratio": float(np.mean(keep_ratios)),
            "std_keep_ratio": float(np.std(keep_ratios)),
            "avg_compression_ratio": float(np.mean(compression_ratios)),
            "avg_center_prune_rate": float(np.mean(center_prune_rates)),
            "avg_border_prune_rate": float(np.mean(border_prune_rates)),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "aggregate_pruning_stats.json"
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved aggregate stats to {path}")

    # Print summary
    logger.info("=" * 60)
    logger.info("AGGREGATE PRUNING STATISTICS")
    logger.info("=" * 60)
    for task, s in stats.items():
        logger.info(
            f"  {task:>12s}: complexity={s['avg_complexity']:.3f} +/- {s['std_complexity']:.3f}, "
            f"keep_ratio={s['avg_keep_ratio']:.3f}, "
            f"center_prune={s['avg_center_prune_rate']:.1%}, "
            f"border_prune={s['avg_border_prune_rate']:.1%}"
        )


# ===================================================================
# Main orchestration
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate enhanced token pruning visualizations for TAPS-VLM paper."
    )
    parser.add_argument(
        "--num_samples", type=int, default=4,
        help="Number of samples per dataset to visualize (default: 4).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for model inference (default: cuda).",
    )
    parser.add_argument(
        "--model_path", type=str,
        default="/root/autodl-tmp/models/llava-1.5-7b-hf",
        help="Path to LLaVA-1.5-7B model.",
    )
    parser.add_argument(
        "--data_dir", type=str,
        default=str(PROJECT_ROOT / "data"),
        help="Base directory for cached datasets.",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default=str(OUTPUT_DIR),
        help="Output directory for generated figures.",
    )
    parser.add_argument(
        "--skip_tasks", type=str, nargs="*", default=[],
        help="Task types to skip (e.g., textvqa mmbench).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # ---- Step 1: Load model ----
    logger.info(f"Loading model from {args.model_path} ...")
    model = LLaVATAPSModel(args.model_path, device=args.device)
    logger.info("Model loaded successfully.")

    # ---- Step 2: Load datasets ----
    logger.info("Loading datasets ...")
    task_samples: Dict[str, List[Dict]] = {}
    n = args.num_samples

    if "pope" not in args.skip_tasks:
        try:
            task_samples["pope"] = load_pope_samples(args.data_dir, n)
        except Exception as e:
            logger.warning(f"Failed to load POPE: {e}")

    if "textvqa" not in args.skip_tasks:
        try:
            task_samples["textvqa"] = load_textvqa_samples(args.data_dir, n)
        except Exception as e:
            logger.warning(f"Failed to load TextVQA: {e}")

    if "scienceqa" not in args.skip_tasks:
        try:
            task_samples["scienceqa"] = load_scienceqa_samples(args.data_dir, n)
        except Exception as e:
            logger.warning(f"Failed to load ScienceQA: {e}")

    if "mmbench" not in args.skip_tasks:
        try:
            task_samples["mmbench"] = load_mmbench_samples(args.data_dir, n)
        except Exception as e:
            logger.warning(f"Failed to load MMBench: {e}")

    if not task_samples:
        logger.error("No datasets loaded. Cannot generate visualizations.")
        sys.exit(1)

    logger.info(f"Datasets loaded: {', '.join(f'{k}({len(v)})' for k, v in task_samples.items())}")

    # ---- Step 3: Extract attention & pruning data for all samples ----
    logger.info("Extracting attention and pruning data ...")
    task_vis_data: Dict[str, List[Dict[str, Any]]] = {}
    all_images: Dict[str, List[Image.Image]] = {}

    for task_type, samples in task_samples.items():
        task_vis_data[task_type] = []
        all_images[task_type] = []
        for idx, sample in enumerate(samples):
            logger.info(f"  Processing {task_type} sample {idx+1}/{len(samples)} ...")
            try:
                image = sample["image"]
                if not isinstance(image, Image.Image):
                    image = Image.open(image).convert("RGB")
                else:
                    image = image.convert("RGB")

                question = sample["question"]
                vd = extract_attention_and_pruning(model, image, question)
                vd["question_text"] = question
                vd["task_type"] = task_type
                task_vis_data[task_type].append(vd)
                all_images[task_type].append(image)
            except Exception as e:
                logger.warning(f"  Error on {task_type} sample {idx}: {e}")
                import traceback
                traceback.print_exc()

    # ---- Step 4: Generate figures ----
    logger.info("=" * 60)
    logger.info("GENERATING FIGURES")
    logger.info("=" * 60)

    # Figure 1: Attention before/after pruning (one per POPE sample)
    logger.info("Figure 1: Attention Before/After Pruning ...")
    pope_vis = task_vis_data.get("pope", [])
    pope_imgs = all_images.get("pope", [])
    for i in range(min(len(pope_vis), len(pope_imgs))):
        fig1_attention_before_after(
            pope_imgs[i],
            task_samples["pope"][i]["question"],
            pope_vis[i],
            sample_idx=i,
            output_dir=output_dir,
        )

    # Also generate fig1 for one sample from each other task if available
    for task in ["textvqa", "scienceqa", "mmbench"]:
        if task in task_vis_data and task_vis_data[task]:
            img = all_images[task][0]
            vd = task_vis_data[task][0]
            fig1_attention_before_after(
                img, task_samples[task][0]["question"], vd,
                sample_idx=f"{task}_0",
                output_dir=output_dir,
            )

    # Figure 2: Cross-task pruning patterns
    logger.info("Figure 2: Cross-Task Pruning Patterns ...")
    fig2_cross_task_pruning_patterns(task_vis_data, output_dir=output_dir)

    # Figure 3: Pruned region analysis (use POPE samples)
    logger.info("Figure 3: Pruned Region Analysis ...")
    # Combine samples from all tasks for diversity
    combined_images = []
    combined_vis = []
    for task in ["pope", "textvqa", "scienceqa", "mmbench"]:
        if task in task_vis_data and task_vis_data[task]:
            combined_images.append(all_images[task][0])
            combined_vis.append(task_vis_data[task][0])
    fig3_pruned_region_analysis(combined_images, combined_vis, output_dir=output_dir)

    # Figure 4: Progressive pruning
    logger.info("Figure 4: Progressive Pruning Visualization ...")
    # Use all collected vis_data for the curve, but show heatmaps for first sample
    all_vis = []
    for task in task_vis_data:
        all_vis.extend(task_vis_data[task])
    fig4_progressive_pruning(all_vis, output_dir=output_dir)

    # Figure 5: Layer-wise attention evolution (for first POPE sample)
    logger.info("Figure 5: Layer-wise Attention Evolution ...")
    if pope_vis:
        fig5_layerwise_attention_evolution(pope_vis[0], output_dir=output_dir, sample_idx=0)

    # Save aggregate stats
    logger.info("Saving aggregate statistics ...")
    save_aggregate_stats(task_vis_data, output_dir=output_dir)

    # ---- Summary ----
    logger.info("=" * 60)
    logger.info("VISUALIZATION COMPLETE")
    logger.info("=" * 60)
    total_figs = 0
    for f in output_dir.iterdir():
        if f.suffix in (".pdf", ".png"):
            total_figs += 1
    logger.info(f"Total files generated: {total_figs}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("Figures are 300 DPI, suitable for publication.")


if __name__ == "__main__":
    main()
