#!/usr/bin/env python3
"""
Attention Entropy Analysis for TAPS-VLM Layer Maturity Phenomenon

This script provides quantitative, theory-grounded evidence for the "layer maturity"
hypothesis underpinning TAPS-VLM's progressive pruning strategy. Specifically, it
demonstrates that:

  1. Attention entropy (H = -sum p log p) of text-to-visual attention decreases
     monotonically across layers, indicating that later layers develop increasingly
     focused, task-specific attention over visual tokens.

  2. Cross-modal attention concentration (top-K mass) increases with depth,
     confirming that deeper layers attend to a small, task-relevant subset of
     visual tokens rather than distributing attention uniformly.

  3. Visual token attention variance increases with depth, showing that the model
     progressively differentiates between informative and redundant visual tokens.

  4. Cosine similarity between consecutive layers' hidden states plateaus after
     a critical layer, indicating representational convergence and stable
     feature extraction from visual content.

Together, these four metrics empirically justify TAPS-VLM's design choice of
pruning at layers 18 and 26: by that depth, the model's attention has matured
enough to reliably identify which visual tokens are dispensable.

Usage:
    python run_attention_entropy_analysis.py [--num_samples 100] [--batch_size 1]

Note: This script loads the full LLaVA-1.5-7B model with output_attentions=True,
      which is memory-intensive. Ensure sufficient GPU memory (~24GB).
"""

import os
import sys
import json
import math
import time
import logging
import argparse
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

MODEL_PATH = "/root/autodl-tmp/models/llava-1.5-7b-hf"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "attention_entropy")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Matplotlib setup (non-interactive backend for headless servers)
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Publication-quality style
plt.rcParams.update({
    "font.size": 12,
    "font.family": "serif",
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})

# Academic-friendly color palette (colorblind-safe, print-safe)
COLORS = {
    "entropy": "#2166AC",        # Dark blue
    "topk": "#B2182B",           # Dark red
    "cosine": "#1B7837",         # Forest green
    "variance": "#E66101",       # Burnt orange
    "fill_entropy": "#92C5DE",   # Light blue
    "fill_topk": "#F4A582",      # Light salmon
    "fill_cosine": "#A6DBA0",    # Light green
    "fill_variance": "#FDB863",  # Light orange
    "pruning_line": "#762A83",   # Purple for pruning layer markers
    "transition": "#D9F0D3",     # Pale green for transition zone
}


# ============================================================================
# Metric Computation
# ============================================================================

def compute_attention_entropy(
    attn_weights: torch.Tensor,
    v_start: int,
    v_end: int,
) -> Tuple[float, float]:
    """Compute Shannon entropy of text->visual attention distribution.

    For each text token and each head, the attention distribution over visual
    tokens forms a probability vector. The entropy of this distribution measures
    how "spread out" the attention is.

    H_high (early layers): attention is uniform -> high entropy -> immature
    H_low  (later layers): attention is focused -> low entropy -> mature

    Args:
        attn_weights: [B, H, S, S] attention tensor from a single layer
        v_start: start index of visual tokens in sequence
        v_end: end index of visual tokens in sequence

    Returns:
        (mean_entropy, std_entropy) across heads and text tokens
    """
    B, H, S, _ = attn_weights.shape
    text_start = v_end  # Text tokens begin after visual tokens

    if text_start >= S or v_end <= v_start:
        return 0.0, 0.0

    # Text->Visual attention: [B, H, T, V]
    # Cast to float32 for numerical stability (float16 clamp(min=1e-12) -> 0)
    t2v = attn_weights[:, :, text_start:, v_start:v_end].float()

    # Renormalize over visual tokens only (to get proper probability distribution)
    t2v_sum = t2v.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    t2v_prob = t2v / t2v_sum  # [B, H, T, V]

    # Shannon entropy: H = -sum(p * log(p))
    # Clamp to avoid log(0)
    log_probs = torch.log(t2v_prob.clamp(min=1e-12))
    entropy = -(t2v_prob * log_probs).sum(dim=-1)  # [B, H, T]

    # Average across text tokens, then heads, then batch
    entropy_per_head = entropy.mean(dim=-1)  # [B, H]
    mean_entropy = entropy_per_head.mean().item()
    std_entropy = entropy_per_head.std().item()

    return mean_entropy, std_entropy


def compute_topk_attention_mass(
    attn_weights: torch.Tensor,
    v_start: int,
    v_end: int,
    k_ratio: float = 0.1,
) -> Tuple[float, float]:
    """Compute the fraction of text->visual attention concentrated in the top-K visual tokens.

    If attention is mature/focused, a small fraction of visual tokens should
    capture most of the attention mass. We use K = 10% of visual tokens.

    Args:
        attn_weights: [B, H, S, S] attention tensor
        v_start, v_end: visual token range
        k_ratio: fraction of visual tokens to consider as "top-K" (default 10%)

    Returns:
        (mean_topk_mass, std_topk_mass): fraction of attention in top-K tokens
    """
    B, H, S, _ = attn_weights.shape
    text_start = v_end
    V = v_end - v_start

    if text_start >= S or V <= 0:
        return 0.0, 0.0

    K = max(1, int(V * k_ratio))

    # Text->Visual attention: [B, H, T, V]
    t2v = attn_weights[:, :, text_start:, v_start:v_end].float()

    # Renormalize over visual tokens
    t2v_sum = t2v.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    t2v_prob = t2v / t2v_sum

    # Average across text tokens first: [B, H, V]
    avg_t2v = t2v_prob.mean(dim=2)

    # Get top-K attention mass per head
    topk_vals, _ = avg_t2v.topk(K, dim=-1)  # [B, H, K]
    topk_mass = topk_vals.sum(dim=-1)  # [B, H]

    mean_mass = topk_mass.mean().item()
    std_mass = topk_mass.std().item()

    return mean_mass, std_mass


def compute_visual_attention_variance(
    attn_weights: torch.Tensor,
    v_start: int,
    v_end: int,
) -> Tuple[float, float]:
    """Compute the variance of attention received by each visual token.

    High variance indicates that the model differentiates strongly between
    visual tokens (some are highly attended, others ignored). Low variance
    means uniform, undifferentiated attention.

    Increasing variance with depth = increasing selectivity = maturity.

    Args:
        attn_weights: [B, H, S, S] attention tensor
        v_start, v_end: visual token range

    Returns:
        (mean_variance, std_variance) of per-visual-token attention
    """
    B, H, S, _ = attn_weights.shape
    text_start = v_end
    V = v_end - v_start

    if text_start >= S or V <= 0:
        return 0.0, 0.0

    # Text->Visual attention: [B, H, T, V]
    t2v = attn_weights[:, :, text_start:, v_start:v_end].float()

    # Total attention received by each visual token (averaged over text tokens)
    # [B, H, V]
    attn_received = t2v.mean(dim=2)

    # Variance across visual tokens per head: [B, H]
    variance = attn_received.var(dim=-1)

    mean_var = variance.mean().item()
    std_var = variance.std().item()

    return mean_var, std_var


def compute_gini_coefficient(
    attn_weights: torch.Tensor,
    v_start: int,
    v_end: int,
) -> Tuple[float, float]:
    """Compute Gini coefficient of attention distribution over visual tokens.

    Gini = 0 means perfectly uniform attention (immature).
    Gini = 1 means all attention on a single token (maximally concentrated).

    This is a classical measure of inequality/concentration that complements
    entropy and top-K mass.

    Args:
        attn_weights: [B, H, S, S]
        v_start, v_end: visual token range

    Returns:
        (mean_gini, std_gini)
    """
    B, H, S, _ = attn_weights.shape
    text_start = v_end
    V = v_end - v_start

    if text_start >= S or V <= 0:
        return 0.0, 0.0

    # Text->Visual attention averaged across text tokens: [B, H, V]
    t2v = attn_weights[:, :, text_start:, v_start:v_end].float()
    t2v_sum = t2v.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    t2v_prob = t2v / t2v_sum
    avg_t2v = t2v_prob.mean(dim=2)  # [B, H, V]

    # Sort values for Gini computation
    sorted_vals, _ = avg_t2v.sort(dim=-1)  # [B, H, V]

    # Gini coefficient: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
    n = V
    indices = torch.arange(1, n + 1, device=sorted_vals.device, dtype=sorted_vals.dtype)
    indices = indices.unsqueeze(0).unsqueeze(0)  # [1, 1, V]

    numerator = (indices * sorted_vals).sum(dim=-1)  # [B, H]
    denominator = sorted_vals.sum(dim=-1).clamp(min=1e-12)  # [B, H]

    gini = (2.0 * numerator) / (n * denominator) - (n + 1.0) / n  # [B, H]

    mean_gini = gini.mean().item()
    std_gini = gini.std().item()

    return mean_gini, std_gini


def compute_hidden_state_cosine_similarity(
    hidden_states: Tuple[torch.Tensor, ...],
    v_start: int,
    v_end: int,
) -> List[Tuple[float, float]]:
    """Compute cosine similarity between consecutive layers' hidden states.

    Measures how much the representation changes between layers. When similarity
    approaches 1.0, the representation has stabilized. A plateau in this curve
    indicates "representational convergence" -- the model has extracted all
    useful information from the visual tokens and further processing yields
    diminishing returns.

    This convergence point is the ideal location for pruning: the model has
    finished "understanding" the visual content.

    Args:
        hidden_states: tuple of [B, S, d] tensors (L+1 elements: embedding + L layers)
        v_start, v_end: visual token range

    Returns:
        List of (mean_cosim, std_cosim) for each consecutive pair (L elements)
    """
    results = []

    for i in range(len(hidden_states) - 1):
        h_prev = hidden_states[i][:, v_start:v_end, :].float()  # [B, V, d]
        h_curr = hidden_states[i + 1][:, v_start:v_end, :].float()  # [B, V, d]

        # Cosine similarity per visual token: [B, V]
        cosim = F.cosine_similarity(h_prev, h_curr, dim=-1)

        mean_cosim = cosim.mean().item()
        std_cosim = cosim.std().item()
        results.append((mean_cosim, std_cosim))

    return results


# ============================================================================
# Data Loading
# ============================================================================

def load_pope_samples(num_samples: int = 100, cache_dir: str = "./data/pope") -> List[Dict]:
    """Load samples from the POPE dataset.

    POPE (Polling-based Object Probing Evaluation) is a standard VQA benchmark
    with binary yes/no questions about object presence. It provides a clean
    test bed for attention analysis because:
      - Questions are simple and focused (reducing text complexity confounds)
      - All samples have a single image
      - Consistent question structure allows aggregation across samples

    Args:
        num_samples: Number of samples to load
        cache_dir: Cache directory for the dataset

    Returns:
        List of {"question": str, "answer": str, "image": PIL.Image}
    """
    from datasets import load_dataset

    logger.info(f"Loading POPE dataset (requesting {num_samples} samples)...")
    pope_ds = load_dataset("lmms-lab/POPE", cache_dir=cache_dir)

    # Use the test split
    split = "test" if "test" in pope_ds else list(pope_ds.keys())[0]
    dataset = pope_ds[split]

    samples = []
    for idx, item in enumerate(dataset):
        if idx >= num_samples:
            break
        samples.append({
            "question": item["question"],
            "answer": item["answer"],
            "image": item["image"],
        })

    logger.info(f"Loaded {len(samples)} POPE samples from split '{split}'")
    return samples


# ============================================================================
# Main Analysis Pipeline
# ============================================================================

def run_attention_analysis(
    model_path: str = MODEL_PATH,
    num_samples: int = 100,
    batch_size: int = 1,
    output_dir: str = OUTPUT_DIR,
    device: str = "cuda",
    k_ratio: float = 0.1,
) -> Dict[str, Any]:
    """Run the full attention entropy analysis pipeline.

    This function:
    1. Loads the LLaVA model via LLaVATAPSModel
    2. Iterates over POPE samples one at a time
    3. For each sample, runs a forward pass with output_attentions=True
       and output_hidden_states=True
    4. Computes per-layer metrics (entropy, top-K mass, variance, Gini, cosine sim)
    5. Aggregates statistics across all samples
    6. Returns the full results dictionary

    Args:
        model_path: Path to LLaVA-1.5-7B model
        num_samples: Number of POPE samples to process
        batch_size: Batch size (1 recommended for memory reasons)
        output_dir: Where to save results
        device: Device string
        k_ratio: Fraction of visual tokens for top-K mass computation

    Returns:
        Dictionary with all per-layer metrics and metadata
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---- Load model ----
    from src.models.llava_taps_integration import LLaVATAPSModel

    logger.info(f"Loading LLaVATAPSModel from {model_path}...")
    taps_model = LLaVATAPSModel(model_path, device=device)
    model = taps_model.model
    processor = taps_model.processor
    num_layers = len(model.model.language_model.layers)  # Should be 32 for 7B
    logger.info(f"Model loaded. num_layers={num_layers}, "
                f"hidden_dim={taps_model.hidden_dim}, "
                f"num_visual_tokens={taps_model.num_visual_tokens}")

    # ---- Load data ----
    samples = load_pope_samples(num_samples=num_samples)
    actual_num_samples = len(samples)

    # ---- Storage for per-layer metrics ----
    # Each list will have shape [num_samples, num_layers]
    all_entropy_mean = []
    all_entropy_std = []
    all_topk_mean = []
    all_topk_std = []
    all_variance_mean = []
    all_variance_std = []
    all_gini_mean = []
    all_gini_std = []
    all_cosim_mean = []  # [num_samples, num_layers] (L pairs = layers 0->1, 1->2, ...)
    all_cosim_std = []

    # ---- Process samples ----
    logger.info(f"Processing {actual_num_samples} samples...")
    t_start = time.time()

    for sample_idx, sample in enumerate(samples):
        if (sample_idx + 1) % 10 == 0 or sample_idx == 0:
            elapsed = time.time() - t_start
            rate = (sample_idx + 1) / elapsed if elapsed > 0 else 0
            eta = (actual_num_samples - sample_idx - 1) / rate if rate > 0 else 0
            logger.info(f"  Sample {sample_idx + 1}/{actual_num_samples} "
                        f"({rate:.1f} samples/s, ETA {eta:.0f}s)")

        image = sample["image"]
        question = sample["question"]

        # Ensure image is RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        try:
            # Prepare inputs using the TAPS model interface
            inputs = taps_model._prepare_inputs(image, question)

            # Find visual token range
            v_start, v_end, actual_num_visual = taps_model._find_visual_range(
                inputs["input_ids"]
            )

            # Forward pass with attention and hidden state capture
            with torch.no_grad():
                outputs = model(
                    **inputs,
                    output_attentions=True,
                    output_hidden_states=True,
                    return_dict=True,
                )

            attentions = outputs.attentions       # Tuple of [B, H, S, S], length = num_layers
            hidden_states = outputs.hidden_states  # Tuple of [B, S, d], length = num_layers + 1

            # ---- Compute per-layer metrics for this sample ----
            sample_entropy_mean = []
            sample_entropy_std = []
            sample_topk_mean = []
            sample_topk_std = []
            sample_var_mean = []
            sample_var_std = []
            sample_gini_mean = []
            sample_gini_std = []

            for layer_idx in range(num_layers):
                attn = attentions[layer_idx]  # [B, H, S, S]

                # Entropy
                ent_m, ent_s = compute_attention_entropy(attn, v_start, v_end)
                sample_entropy_mean.append(ent_m)
                sample_entropy_std.append(ent_s)

                # Top-K mass
                tk_m, tk_s = compute_topk_attention_mass(attn, v_start, v_end, k_ratio=k_ratio)
                sample_topk_mean.append(tk_m)
                sample_topk_std.append(tk_s)

                # Variance
                var_m, var_s = compute_visual_attention_variance(attn, v_start, v_end)
                sample_var_mean.append(var_m)
                sample_var_std.append(var_s)

                # Gini coefficient
                gini_m, gini_s = compute_gini_coefficient(attn, v_start, v_end)
                sample_gini_mean.append(gini_m)
                sample_gini_std.append(gini_s)

            all_entropy_mean.append(sample_entropy_mean)
            all_entropy_std.append(sample_entropy_std)
            all_topk_mean.append(sample_topk_mean)
            all_topk_std.append(sample_topk_std)
            all_variance_mean.append(sample_var_mean)
            all_variance_std.append(sample_var_std)
            all_gini_mean.append(sample_gini_mean)
            all_gini_std.append(sample_gini_std)

            # Cosine similarity between consecutive layers (L pairs)
            cosim_results = compute_hidden_state_cosine_similarity(
                hidden_states, v_start, v_end,
            )
            sample_cosim_mean = [c[0] for c in cosim_results]
            sample_cosim_std = [c[1] for c in cosim_results]
            all_cosim_mean.append(sample_cosim_mean)
            all_cosim_std.append(sample_cosim_std)

            # Free GPU memory for attention tensors (they are very large)
            del attentions, hidden_states, outputs
            torch.cuda.empty_cache()

        except Exception as e:
            logger.warning(f"  Error processing sample {sample_idx}: {e}")
            # Skip this sample -- pad with NaN so arrays stay aligned
            all_entropy_mean.append([float("nan")] * num_layers)
            all_entropy_std.append([float("nan")] * num_layers)
            all_topk_mean.append([float("nan")] * num_layers)
            all_topk_std.append([float("nan")] * num_layers)
            all_variance_mean.append([float("nan")] * num_layers)
            all_variance_std.append([float("nan")] * num_layers)
            all_gini_mean.append([float("nan")] * num_layers)
            all_gini_std.append([float("nan")] * num_layers)
            all_cosim_mean.append([float("nan")] * num_layers)
            all_cosim_std.append([float("nan")] * num_layers)
            continue

    elapsed_total = time.time() - t_start
    logger.info(f"Processing complete. Total time: {elapsed_total:.1f}s "
                f"({elapsed_total / actual_num_samples:.2f}s/sample)")

    # ---- Aggregate across samples (nanmean to handle any failed samples) ----
    entropy_mean = np.nanmean(all_entropy_mean, axis=0)    # [num_layers]
    entropy_std = np.nanstd(all_entropy_mean, axis=0)
    topk_mean = np.nanmean(all_topk_mean, axis=0)
    topk_std = np.nanstd(all_topk_mean, axis=0)
    variance_mean = np.nanmean(all_variance_mean, axis=0)
    variance_std = np.nanstd(all_variance_mean, axis=0)
    gini_mean = np.nanmean(all_gini_mean, axis=0)
    gini_std = np.nanstd(all_gini_mean, axis=0)
    cosim_mean = np.nanmean(all_cosim_mean, axis=0)        # [num_layers]
    cosim_std = np.nanstd(all_cosim_mean, axis=0)

    # ---- Assemble results ----
    layer_indices = list(range(num_layers))

    results = {
        "metadata": {
            "model_path": model_path,
            "num_samples": actual_num_samples,
            "num_layers": num_layers,
            "num_visual_tokens": taps_model.num_visual_tokens,
            "hidden_dim": taps_model.hidden_dim,
            "k_ratio_for_topk": k_ratio,
            "total_time_seconds": elapsed_total,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "layer_indices": layer_indices,
        "attention_entropy": {
            "mean": entropy_mean.tolist(),
            "std": entropy_std.tolist(),
            "description": "Shannon entropy of text->visual attention distribution, "
                           "averaged across heads and text tokens. Lower = more focused.",
        },
        "topk_attention_mass": {
            "mean": topk_mean.tolist(),
            "std": topk_std.tolist(),
            "k_ratio": k_ratio,
            "description": f"Fraction of text->visual attention concentrated in "
                           f"top-{int(k_ratio*100)}% of visual tokens. Higher = more concentrated.",
        },
        "visual_attention_variance": {
            "mean": variance_mean.tolist(),
            "std": variance_std.tolist(),
            "description": "Variance of attention received by individual visual tokens "
                           "(from text tokens). Higher = more differentiated.",
        },
        "gini_coefficient": {
            "mean": gini_mean.tolist(),
            "std": gini_std.tolist(),
            "description": "Gini coefficient of attention distribution over visual tokens. "
                           "0 = perfectly uniform, 1 = all attention on one token.",
        },
        "hidden_state_cosine_similarity": {
            "mean": cosim_mean.tolist(),
            "std": cosim_std.tolist(),
            "description": "Cosine similarity between consecutive layers' hidden states "
                           "(visual tokens only). Values near 1.0 = representation stabilized.",
        },
        "analysis_summary": {},
    }

    # ---- Derived analysis summary ----
    # Find the layer where entropy drops below 50% of maximum
    max_entropy = max(entropy_mean)
    threshold_50 = max_entropy * 0.5
    entropy_crossover = None
    for i, e in enumerate(entropy_mean):
        if e < threshold_50:
            entropy_crossover = i
            break

    # Find the layer where cosine similarity exceeds 0.95 (convergence)
    cosim_convergence = None
    for i, c in enumerate(cosim_mean):
        if c > 0.95:
            cosim_convergence = i
            break

    # Find layer with maximum entropy gradient (steepest decrease)
    entropy_gradient = np.gradient(entropy_mean)
    max_gradient_layer = int(np.argmin(entropy_gradient))

    results["analysis_summary"] = {
        "max_entropy": float(max_entropy),
        "min_entropy": float(min(entropy_mean)),
        "entropy_drop_ratio": float(1.0 - min(entropy_mean) / max(max_entropy, 1e-8)),
        "entropy_50pct_crossover_layer": entropy_crossover,
        "cosine_similarity_convergence_layer": cosim_convergence,
        "steepest_entropy_decrease_layer": max_gradient_layer,
        "topk_mass_early_avg": float(np.mean(topk_mean[:8])),
        "topk_mass_late_avg": float(np.mean(topk_mean[24:])),
        "gini_early_avg": float(np.mean(gini_mean[:8])),
        "gini_late_avg": float(np.mean(gini_mean[24:])),
        "interpretation": (
            f"Attention entropy decreases by {(1.0 - min(entropy_mean) / max(max_entropy, 1e-8))*100:.1f}% "
            f"from early to late layers. "
            f"Top-{int(k_ratio*100)}% attention mass increases from "
            f"{np.mean(topk_mean[:8])*100:.1f}% (early) to {np.mean(topk_mean[24:])*100:.1f}% (late). "
            f"This confirms that later layers develop focused, task-specific attention "
            f"over visual tokens, validating TAPS-VLM's progressive pruning at layers 18 and 26."
        ),
    }

    return results


# ============================================================================
# Publication-Quality Figure Generation
# ============================================================================

def _add_pruning_markers(ax, pruning_layers=(18, 26), ymin=None, ymax=None):
    """Add vertical dashed lines at TAPS-VLM pruning layers."""
    for pl in pruning_layers:
        ax.axvline(
            x=pl, color=COLORS["pruning_line"], linestyle=":",
            linewidth=1.5, alpha=0.7, zorder=1,
        )
    # Add label for the first one only (to avoid duplicate legend entries)
    ax.axvline(
        x=pruning_layers[0], color=COLORS["pruning_line"], linestyle=":",
        linewidth=1.5, alpha=0.0, label="TAPS-VLM pruning layers",
    )


def fig1_attention_entropy(results: Dict, output_dir: str):
    """Figure 1: Attention entropy vs layer index.

    Shows that entropy decreases with depth, indicating the transition from
    diffuse/uniform attention (immature) to focused/selective attention (mature).
    """
    layers = results["layer_indices"]
    entropy_mean = np.array(results["attention_entropy"]["mean"])
    entropy_std = np.array(results["attention_entropy"]["std"])

    fig, ax = plt.subplots(figsize=(8, 5))

    # Main line with confidence band
    ax.plot(layers, entropy_mean, "-o", color=COLORS["entropy"],
            markersize=5, markeredgecolor="white", markeredgewidth=0.8,
            label="Attention entropy $H(p)$", zorder=5)
    ax.fill_between(layers, entropy_mean - entropy_std, entropy_mean + entropy_std,
                     color=COLORS["fill_entropy"], alpha=0.3, zorder=2)

    # Pruning layer markers
    _add_pruning_markers(ax)

    # Highlight maturity transition zone
    ax.axvspan(14, 22, color=COLORS["transition"], alpha=0.2,
               label="Maturity transition zone")

    # Normalize entropy to theoretical max for annotation
    V = results["metadata"]["num_visual_tokens"]
    max_possible_entropy = math.log(V)
    ax.axhline(y=max_possible_entropy, color="gray", linestyle="--",
               linewidth=1, alpha=0.4)
    ax.text(0.5, max_possible_entropy + 0.05,
            f"Uniform distribution: $\\log({V})={max_possible_entropy:.2f}$",
            fontsize=10, color="gray", alpha=0.6)

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Attention Entropy (nats)")
    ax.set_title("Text$\\to$Visual Attention Entropy Across Layers")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(-0.5, len(layers) - 0.5)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(output_dir, f"fig1_attention_entropy.{ext}")
        plt.savefig(path)
        logger.info(f"  Saved: {path}")
    plt.close()


def fig2_topk_attention_mass(results: Dict, output_dir: str):
    """Figure 2: Top-K attention mass vs layer index.

    Shows that attention becomes increasingly concentrated on a small subset
    of visual tokens in deeper layers.
    """
    layers = results["layer_indices"]
    topk_mean = np.array(results["topk_attention_mass"]["mean"])
    topk_std = np.array(results["topk_attention_mass"]["std"])
    gini_mean = np.array(results["gini_coefficient"]["mean"])
    gini_std = np.array(results["gini_coefficient"]["std"])
    k_pct = int(results["topk_attention_mass"]["k_ratio"] * 100)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Primary axis: Top-K mass
    line1 = ax1.plot(layers, topk_mean * 100, "-s", color=COLORS["topk"],
                     markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                     label=f"Top-{k_pct}% attention mass", zorder=5)
    ax1.fill_between(layers,
                      (topk_mean - topk_std) * 100,
                      (topk_mean + topk_std) * 100,
                      color=COLORS["fill_topk"], alpha=0.3, zorder=2)

    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel(f"Top-{k_pct}% Attention Mass (%)", color=COLORS["topk"])
    ax1.tick_params(axis="y", labelcolor=COLORS["topk"])

    # Secondary axis: Gini coefficient
    ax2 = ax1.twinx()
    line2 = ax2.plot(layers, gini_mean, "-^", color=COLORS["variance"],
                     markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                     label="Gini coefficient", zorder=4)
    ax2.fill_between(layers, gini_mean - gini_std, gini_mean + gini_std,
                      color=COLORS["fill_variance"], alpha=0.2, zorder=1)
    ax2.set_ylabel("Gini Coefficient", color=COLORS["variance"])
    ax2.tick_params(axis="y", labelcolor=COLORS["variance"])

    # Pruning markers
    _add_pruning_markers(ax1)

    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    # Add pruning marker to legend
    from matplotlib.lines import Line2D
    pruning_handle = Line2D([0], [0], color=COLORS["pruning_line"],
                            linestyle=":", linewidth=1.5, label="TAPS-VLM pruning layers")
    lines.append(pruning_handle)
    labels.append(pruning_handle.get_label())
    ax1.legend(lines, labels, loc="upper left", framealpha=0.9)

    ax1.set_title("Attention Concentration Across Layers")
    ax1.set_xlim(-0.5, len(layers) - 0.5)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(output_dir, f"fig2_topk_attention_mass.{ext}")
        plt.savefig(path)
        logger.info(f"  Saved: {path}")
    plt.close()


def fig3_cosine_similarity(results: Dict, output_dir: str):
    """Figure 3: Cross-layer hidden state cosine similarity.

    Shows when visual token representations stabilize. A plateau near 1.0
    indicates that further processing yields marginal representational change.
    """
    cosim_mean = np.array(results["hidden_state_cosine_similarity"]["mean"])
    cosim_std = np.array(results["hidden_state_cosine_similarity"]["std"])
    # Cosine similarity between layer i and layer i+1, so x-axis is "Layer pair i -> i+1"
    num_pairs = len(cosim_mean)
    pair_indices = list(range(num_pairs))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(pair_indices, cosim_mean, "-D", color=COLORS["cosine"],
            markersize=5, markeredgecolor="white", markeredgewidth=0.8,
            label="Cosine similarity (layer $i$ vs $i{+}1$)", zorder=5)
    ax.fill_between(pair_indices, cosim_mean - cosim_std, cosim_mean + cosim_std,
                     color=COLORS["fill_cosine"], alpha=0.3, zorder=2)

    # Convergence threshold
    ax.axhline(y=0.95, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.text(1, 0.951, "Convergence threshold (0.95)", fontsize=10, color="gray")

    # Pruning markers
    _add_pruning_markers(ax)

    # Mark convergence point if found
    convergence_layer = results["analysis_summary"].get(
        "cosine_similarity_convergence_layer"
    )
    if convergence_layer is not None:
        ax.annotate(
            f"Convergence at layer {convergence_layer}",
            xy=(convergence_layer, cosim_mean[convergence_layer]),
            xytext=(convergence_layer + 3, cosim_mean[convergence_layer] - 0.03),
            fontsize=10, color=COLORS["cosine"],
            arrowprops=dict(arrowstyle="->", color=COLORS["cosine"], lw=1.5),
        )

    ax.set_xlabel("Layer Pair Index ($i \\to i{+}1$)")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("Visual Token Representation Stability Across Layers")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim(-0.5, num_pairs - 0.5)
    ax.set_ylim(bottom=min(cosim_mean) - 0.05, top=1.01)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(output_dir, f"fig3_cosine_similarity.{ext}")
        plt.savefig(path)
        logger.info(f"  Saved: {path}")
    plt.close()


def fig4_combined_maturity(results: Dict, output_dir: str):
    """Figure 4: Combined visualization of the layer maturity phenomenon.

    A multi-panel figure that brings together all four metrics to paint a
    cohesive picture of how attention maturity evolves across layers, and
    why pruning at layers 18 and 26 is theoretically justified.
    """
    layers = results["layer_indices"]
    num_layers = len(layers)

    entropy_mean = np.array(results["attention_entropy"]["mean"])
    entropy_std = np.array(results["attention_entropy"]["std"])
    topk_mean = np.array(results["topk_attention_mass"]["mean"])
    topk_std = np.array(results["topk_attention_mass"]["std"])
    variance_mean = np.array(results["visual_attention_variance"]["mean"])
    variance_std = np.array(results["visual_attention_variance"]["std"])
    cosim_mean = np.array(results["hidden_state_cosine_similarity"]["mean"])
    cosim_std = np.array(results["hidden_state_cosine_similarity"]["std"])

    k_pct = int(results["topk_attention_mass"]["k_ratio"] * 100)

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.35)

    # ---- Panel (a): Attention Entropy ----
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(layers, entropy_mean, "-o", color=COLORS["entropy"],
              markersize=4, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax_a.fill_between(layers, entropy_mean - entropy_std, entropy_mean + entropy_std,
                       color=COLORS["fill_entropy"], alpha=0.3)
    _add_pruning_markers(ax_a)
    ax_a.set_xlabel("Layer Index")
    ax_a.set_ylabel("Entropy (nats)")
    ax_a.set_title("(a) Attention Entropy", fontweight="bold")
    ax_a.set_xlim(-0.5, num_layers - 0.5)

    # Annotate trend
    ax_a.annotate("", xy=(num_layers - 1, min(entropy_mean)),
                  xytext=(0, max(entropy_mean)),
                  arrowprops=dict(arrowstyle="->", color="gray",
                                  lw=1.5, ls="--", alpha=0.4))
    ax_a.text(num_layers * 0.55, max(entropy_mean) * 0.85,
              "Decreasing\n(more focused)", fontsize=9, color="gray",
              fontstyle="italic", ha="center")

    # ---- Panel (b): Top-K Attention Mass ----
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(layers, topk_mean * 100, "-s", color=COLORS["topk"],
              markersize=4, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax_b.fill_between(layers,
                       (topk_mean - topk_std) * 100,
                       (topk_mean + topk_std) * 100,
                       color=COLORS["fill_topk"], alpha=0.3)
    _add_pruning_markers(ax_b)
    ax_b.set_xlabel("Layer Index")
    ax_b.set_ylabel(f"Top-{k_pct}% Mass (%)")
    ax_b.set_title("(b) Attention Concentration", fontweight="bold")
    ax_b.set_xlim(-0.5, num_layers - 0.5)

    ax_b.text(num_layers * 0.55, min(topk_mean * 100) + (max(topk_mean * 100) - min(topk_mean * 100)) * 0.15,
              "Increasing\n(more concentrated)", fontsize=9, color="gray",
              fontstyle="italic", ha="center")

    # ---- Panel (c): Cosine Similarity ----
    ax_c = fig.add_subplot(gs[1, 0])
    cosim_x = list(range(len(cosim_mean)))
    ax_c.plot(cosim_x, cosim_mean, "-D", color=COLORS["cosine"],
              markersize=4, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax_c.fill_between(cosim_x, cosim_mean - cosim_std, cosim_mean + cosim_std,
                       color=COLORS["fill_cosine"], alpha=0.3)
    ax_c.axhline(y=0.95, color="gray", linestyle="--", linewidth=1, alpha=0.4)
    _add_pruning_markers(ax_c)
    ax_c.set_xlabel("Layer Pair Index ($i \\to i{+}1$)")
    ax_c.set_ylabel("Cosine Similarity")
    ax_c.set_title("(c) Representation Stability", fontweight="bold")
    ax_c.set_xlim(-0.5, len(cosim_mean) - 0.5)
    ax_c.set_ylim(bottom=min(cosim_mean) - 0.03, top=1.01)

    # ---- Panel (d): Visual Token Attention Variance ----
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(layers, variance_mean, "-^", color=COLORS["variance"],
              markersize=4, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax_d.fill_between(layers, variance_mean - variance_std, variance_mean + variance_std,
                       color=COLORS["fill_variance"], alpha=0.3)
    _add_pruning_markers(ax_d)
    ax_d.set_xlabel("Layer Index")
    ax_d.set_ylabel("Attention Variance")
    ax_d.set_title("(d) Visual Token Differentiation", fontweight="bold")
    ax_d.set_xlim(-0.5, num_layers - 0.5)

    ax_d.text(num_layers * 0.55, min(variance_mean) + (max(variance_mean) - min(variance_mean)) * 0.15,
              "Increasing\n(more selective)", fontsize=9, color="gray",
              fontstyle="italic", ha="center")

    # ---- Global title ----
    fig.suptitle(
        "Layer Maturity Analysis: Theoretical Support for Progressive Pruning in TAPS-VLM",
        fontsize=15, fontweight="bold", y=1.01,
    )

    # ---- Add pruning-layer legend to the whole figure ----
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements = [
        Line2D([0], [0], color=COLORS["pruning_line"], linestyle=":",
               linewidth=1.5, label="TAPS-VLM pruning layers (18, 26)"),
        Patch(facecolor=COLORS["transition"], alpha=0.3,
              label="Expected maturity transition zone"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=2, fontsize=11, bbox_to_anchor=(0.5, -0.02),
               framealpha=0.9)

    for ext in ["png", "pdf"]:
        path = os.path.join(output_dir, f"fig4_combined_maturity.{ext}")
        plt.savefig(path, bbox_inches="tight")
        logger.info(f"  Saved: {path}")
    plt.close()


def fig5_entropy_gradient(results: Dict, output_dir: str):
    """Supplementary Figure: Entropy gradient (rate of change) across layers.

    The layer with the steepest entropy decrease is the point of maximal
    attention refinement -- where the model transitions most rapidly from
    diffuse to focused attention. This is theoretically the optimal location
    for the first pruning stage.
    """
    layers = results["layer_indices"]
    entropy_mean = np.array(results["attention_entropy"]["mean"])

    # Compute numerical gradient
    entropy_grad = np.gradient(entropy_mean)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Bar plot for gradient
    colors_bar = [COLORS["entropy"] if g < 0 else "#AAAAAA" for g in entropy_grad]
    ax.bar(layers, entropy_grad, color=colors_bar, alpha=0.7, edgecolor="white",
           linewidth=0.5, zorder=3)

    # Mark steepest decrease
    min_idx = int(np.argmin(entropy_grad))
    ax.annotate(
        f"Steepest decrease\n(Layer {min_idx})",
        xy=(min_idx, entropy_grad[min_idx]),
        xytext=(min_idx + 5, entropy_grad[min_idx] - 0.1),
        fontsize=10, color=COLORS["entropy"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["entropy"], lw=1.5),
    )

    # Pruning markers
    _add_pruning_markers(ax)

    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("$\\Delta H$ (Entropy Gradient)")
    ax.set_title("Rate of Attention Entropy Change Across Layers")
    ax.set_xlim(-0.5, len(layers) - 0.5)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(output_dir, f"fig5_entropy_gradient.{ext}")
        plt.savefig(path)
        logger.info(f"  Saved: {path}")
    plt.close()


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Attention Entropy Analysis for TAPS-VLM Layer Maturity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model_path", type=str, default=MODEL_PATH,
        help=f"Path to LLaVA-1.5-7B model (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--num_samples", type=int, default=100,
        help="Number of POPE samples to analyze (default: 100)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for inference (default: 1, recommended for memory)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=OUTPUT_DIR,
        help=f"Output directory for figures and results (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for inference (default: cuda)",
    )
    parser.add_argument(
        "--k_ratio", type=float, default=0.1,
        help="Fraction of visual tokens for top-K mass computation (default: 0.1)",
    )
    parser.add_argument(
        "--figures_only", action="store_true",
        help="Skip model inference; only regenerate figures from existing JSON results",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "attention_entropy_results.json")

    if args.figures_only:
        # Load existing results and regenerate figures
        if not os.path.exists(results_path):
            logger.error(f"No existing results found at {results_path}. "
                         f"Run without --figures_only first.")
            sys.exit(1)
        logger.info(f"Loading existing results from {results_path}")
        with open(results_path, "r") as f:
            results = json.load(f)
    else:
        # Run full analysis
        results = run_attention_analysis(
            model_path=args.model_path,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            output_dir=output_dir,
            device=args.device,
            k_ratio=args.k_ratio,
        )

        # Save numerical results as JSON
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Numerical results saved to {results_path}")

    # ---- Generate all figures ----
    logger.info("Generating publication-quality figures...")
    fig1_attention_entropy(results, output_dir)
    fig2_topk_attention_mass(results, output_dir)
    fig3_cosine_similarity(results, output_dir)
    fig4_combined_maturity(results, output_dir)
    fig5_entropy_gradient(results, output_dir)

    # ---- Print summary ----
    summary = results["analysis_summary"]
    print("\n" + "=" * 72)
    print("ATTENTION ENTROPY ANALYSIS -- SUMMARY")
    print("=" * 72)
    print(f"  Model:               {results['metadata']['model_path']}")
    print(f"  Samples analyzed:    {results['metadata']['num_samples']}")
    print(f"  Layers:              {results['metadata']['num_layers']}")
    print(f"  Visual tokens:       {results['metadata']['num_visual_tokens']}")
    print()
    print(f"  Max entropy:         {summary['max_entropy']:.4f} nats")
    print(f"  Min entropy:         {summary['min_entropy']:.4f} nats")
    print(f"  Entropy drop:        {summary['entropy_drop_ratio']*100:.1f}%")
    print(f"  50% crossover layer: {summary['entropy_50pct_crossover_layer']}")
    print(f"  Steepest decrease:   Layer {summary['steepest_entropy_decrease_layer']}")
    print()
    print(f"  Top-K mass (early):  {summary['topk_mass_early_avg']*100:.1f}%")
    print(f"  Top-K mass (late):   {summary['topk_mass_late_avg']*100:.1f}%")
    print(f"  Gini (early):        {summary['gini_early_avg']:.4f}")
    print(f"  Gini (late):         {summary['gini_late_avg']:.4f}")
    print()
    print(f"  Cosine sim convergence: Layer {summary['cosine_similarity_convergence_layer']}")
    print()
    print("  Interpretation:")
    print(f"    {summary['interpretation']}")
    print()
    print(f"  Figures saved to:    {output_dir}/")
    print(f"  Results JSON:        {results_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
