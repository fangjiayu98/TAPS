#!/usr/bin/env python3
"""
Multi-method efficiency analysis for TAPS-VLM.

Fairly compares all methods using the same progressive pruning engine:
  - Wall-clock latency (100 samples, 10 warmup)
  - Peak GPU memory
  - Effective FLOPs (Layer-Token Product)
  - KV-cache size during generation

Methods: baseline, fastv, pyramiddrop, taps_fixed, taps_adaptive

Usage:
  python measure_latency.py
  python measure_latency.py --num_samples 200 --num_warmup 20
"""

import os, sys, time, torch, json, gc
import numpy as np
from tqdm import tqdm
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.models.llava_taps_integration import LLaVATAPSModel
from run_multi_ratio import (
    load_benchmark, generate_with_schedule,
    fastv_schedule, sparsevlm_schedule, pyramiddrop_schedule,
    taps_schedule, taps_adaptive_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

NUM_VISUAL = 576
NUM_LAYERS = 32  # LLaVA-1.5-7B has 32 transformer layers
KEEP_RATIO = 0.50

# Methods to benchmark
METHOD_CONFIGS = {
    "baseline":     {"schedule_fn": lambda s: {},
                     "method_name": "baseline"},
    "fastv":        {"schedule_fn": lambda s: fastv_schedule(KEEP_RATIO, NUM_VISUAL),
                     "method_name": "fastv"},
    "sparsevlm":    {"schedule_fn": lambda s: sparsevlm_schedule(KEEP_RATIO, NUM_VISUAL),
                     "method_name": "sparsevlm"},
    "pyramiddrop":  {"schedule_fn": lambda s: pyramiddrop_schedule(KEEP_RATIO, NUM_VISUAL),
                     "method_name": "pyramiddrop"},
    "taps_fixed":   {"schedule_fn": lambda s: taps_schedule(KEEP_RATIO, NUM_VISUAL),
                     "method_name": "taps_fixed"},
    "taps_adaptive": {"schedule_fn": lambda s: taps_adaptive_schedule(s["question"], NUM_VISUAL),
                      "method_name": "taps_adaptive"},
}


def compute_layer_token_product(schedule, num_visual=NUM_VISUAL, num_layers=NUM_LAYERS):
    """Compute effective FLOPs proxy: sum of visual tokens across all layers.

    For baseline: 576 * 32 = 18432
    For FastV {2: 288}: 576*2 + 288*30 = 9792
    For TAPS {18: 460, 26: 288}: 576*18 + 460*8 + 288*6 = 15336

    This is proportional to total attention FLOPs for visual tokens.
    """
    if not schedule:
        return num_visual * num_layers

    sorted_layers = sorted(schedule.keys())
    total = 0
    current_tokens = num_visual

    prev_layer = 0
    for prune_layer in sorted_layers:
        # Layers [prev_layer, prune_layer) have current_tokens visual tokens
        num_layers_segment = prune_layer - prev_layer
        total += current_tokens * num_layers_segment
        # After pruning at this layer
        current_tokens = schedule[prune_layer]
        prev_layer = prune_layer

    # Remaining layers after last prune
    remaining = num_layers - prev_layer
    total += current_tokens * remaining

    return total


def compute_kv_cache_size(schedule, num_visual=NUM_VISUAL, num_layers=NUM_LAYERS,
                          hidden_dim=4096, num_heads=32):
    """Estimate KV-cache size in MB during generation.

    KV-cache stores key and value tensors for each layer.
    After pruning, later layers have smaller KV-cache.
    Size per layer = 2 (K+V) * num_tokens * head_dim * num_heads * 2 (fp16 bytes)
    """
    head_dim = hidden_dim // num_heads
    bytes_per_token_per_layer = 2 * num_heads * head_dim * 2  # K+V, fp16

    if not schedule:
        total_bytes = num_visual * bytes_per_token_per_layer * num_layers
        return total_bytes / (1024 ** 2)

    sorted_layers = sorted(schedule.keys())
    total_bytes = 0
    current_tokens = num_visual

    prev_layer = 0
    for prune_layer in sorted_layers:
        num_layers_segment = prune_layer - prev_layer
        total_bytes += current_tokens * bytes_per_token_per_layer * num_layers_segment
        current_tokens = schedule[prune_layer]
        prev_layer = prune_layer

    remaining = num_layers - prev_layer
    total_bytes += current_tokens * bytes_per_token_per_layer * remaining

    return total_bytes / (1024 ** 2)


def measure_method_latency(model, samples, method_config, max_new_tokens=5, num_warmup=10):
    """Measure wall-clock latency for a method."""
    schedule_fn = method_config["schedule_fn"]
    method_name = method_config["method_name"]

    # Warmup
    for s in samples[:num_warmup]:
        schedule = schedule_fn(s)
        generate_with_schedule(
            model, s["image"], s["question"],
            schedule=schedule, max_new_tokens=max_new_tokens,
            method_name=method_name,
        )
    torch.cuda.synchronize()

    # Measure
    latencies = []
    token_counts = []
    for s in tqdm(samples, desc=f"  {method_name}", leave=False):
        schedule = schedule_fn(s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = generate_with_schedule(
            model, s["image"], s["question"],
            schedule=schedule, max_new_tokens=max_new_tokens,
            method_name=method_name,
        )
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)
        token_counts.append(result["kept_tokens"])

    return {
        "latencies": latencies,
        "token_counts": token_counts,
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "avg_tokens": float(np.mean(token_counts)),
    }


def measure_peak_memory(model, sample, method_config, max_new_tokens=100):
    """Measure peak GPU memory for a method."""
    schedule_fn = method_config["schedule_fn"]
    method_name = method_config["method_name"]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    schedule = schedule_fn(sample)
    generate_with_schedule(
        model, sample["image"], sample["question"],
        schedule=schedule, max_new_tokens=max_new_tokens,
        method_name=method_name,
    )
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return peak_mb


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-method efficiency analysis")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--num_warmup", type=int, default=10)
    parser.add_argument("--output_dir", default="experiments/a_conference_supplement/efficiency")
    parser.add_argument("--methods", nargs="+", default=None,
                       help="Methods to measure (default: all)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "efficiency_results.json")

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading POPE samples...")
    from datasets import load_dataset
    ds = load_dataset('lmms-lab/POPE', split='test', cache_dir='./data/pope')
    samples = []
    for item in ds:
        if len(samples) >= args.num_samples:
            break
        img = item['image']
        if img.mode != 'RGB':
            img = img.convert('RGB')
        samples.append({'image': img, 'question': item['question']})

    logger.info(f"Using {len(samples)} samples ({args.num_warmup} warmup)")

    methods_to_run = args.methods or list(METHOD_CONFIGS.keys())
    all_results = {}

    # ============================================================================
    # Phase 1: Latency measurement (short generation, prefill-dominated)
    # ============================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 1: LATENCY (5-token generation, prefill-dominated)")
    logger.info("=" * 70)

    for method_name in methods_to_run:
        if method_name not in METHOD_CONFIGS:
            continue
        logger.info(f"\nMeasuring {method_name}...")
        config = METHOD_CONFIGS[method_name]
        result = measure_method_latency(model, samples, config,
                                        max_new_tokens=5, num_warmup=args.num_warmup)
        if method_name not in all_results:
            all_results[method_name] = {}
        all_results[method_name]["latency_short"] = {
            "mean_ms": result["mean_ms"],
            "std_ms": result["std_ms"],
            "median_ms": result["median_ms"],
            "p95_ms": result["p95_ms"],
            "avg_tokens": result["avg_tokens"],
        }
        logger.info(f"  {method_name}: {result['mean_ms']:.1f}ms ± {result['std_ms']:.1f}ms, "
                    f"tokens: {result['avg_tokens']:.0f}")

        gc.collect(); torch.cuda.empty_cache()

    # ============================================================================
    # Phase 2: Latency (long generation)
    # ============================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 2: LATENCY (100-token generation)")
    logger.info("=" * 70)

    long_samples = samples[:min(50, len(samples))]
    for method_name in methods_to_run:
        if method_name not in METHOD_CONFIGS:
            continue
        logger.info(f"\nMeasuring {method_name} (long gen)...")
        config = METHOD_CONFIGS[method_name]
        result = measure_method_latency(model, long_samples, config,
                                        max_new_tokens=100, num_warmup=5)
        all_results[method_name]["latency_long"] = {
            "mean_ms": result["mean_ms"],
            "std_ms": result["std_ms"],
            "median_ms": result["median_ms"],
            "p95_ms": result["p95_ms"],
        }
        logger.info(f"  {method_name}: {result['mean_ms']:.1f}ms ± {result['std_ms']:.1f}ms")
        gc.collect(); torch.cuda.empty_cache()

    # ============================================================================
    # Phase 3: Peak memory
    # ============================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 3: PEAK GPU MEMORY")
    logger.info("=" * 70)

    for method_name in methods_to_run:
        if method_name not in METHOD_CONFIGS:
            continue
        config = METHOD_CONFIGS[method_name]
        peak_mb = measure_peak_memory(model, samples[0], config, max_new_tokens=100)
        all_results[method_name]["peak_memory_mb"] = peak_mb
        logger.info(f"  {method_name}: {peak_mb:.0f} MB")

    # ============================================================================
    # Phase 4: Theoretical efficiency metrics
    # ============================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 4: THEORETICAL METRICS (FLOPs proxy, KV-cache)")
    logger.info("=" * 70)

    # Use representative schedules
    representative_sample = {"question": "Is there a cat in the image?"}
    baseline_ltp = compute_layer_token_product({})

    for method_name in methods_to_run:
        if method_name not in METHOD_CONFIGS:
            continue
        config = METHOD_CONFIGS[method_name]
        schedule = config["schedule_fn"](representative_sample)

        ltp = compute_layer_token_product(schedule)
        kv_mb = compute_kv_cache_size(schedule)
        baseline_kv = compute_kv_cache_size({})

        all_results[method_name]["layer_token_product"] = ltp
        all_results[method_name]["flops_reduction_pct"] = float((1 - ltp / baseline_ltp) * 100)
        all_results[method_name]["kv_cache_mb"] = kv_mb
        all_results[method_name]["kv_cache_reduction_pct"] = float((1 - kv_mb / baseline_kv) * 100)
        all_results[method_name]["schedule_example"] = {str(k): v for k, v in schedule.items()}

        logger.info(f"  {method_name}: LTP={ltp}, FLOPs reduction={all_results[method_name]['flops_reduction_pct']:.1f}%, "
                    f"KV={kv_mb:.1f}MB ({all_results[method_name]['kv_cache_reduction_pct']:.1f}% reduction)")

    # ============================================================================
    # Save results
    # ============================================================================
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # ============================================================================
    # Print summary table
    # ============================================================================
    print("\n" + "=" * 120)
    print("MULTI-METHOD EFFICIENCY COMPARISON")
    print("=" * 120)

    baseline_short = all_results.get("baseline", {}).get("latency_short", {}).get("mean_ms", 1)
    baseline_long = all_results.get("baseline", {}).get("latency_long", {}).get("mean_ms", 1)
    baseline_mem = all_results.get("baseline", {}).get("peak_memory_mb", 1)

    header = (f"{'Method':<16} {'Tokens':>7} {'Short(ms)':>10} {'Speedup':>8} "
              f"{'Long(ms)':>10} {'Speedup':>8} {'Memory(MB)':>11} {'MemSave':>8} "
              f"{'FLOPs%':>7} {'KV(MB)':>8}")
    print(header)
    print("-" * 120)

    for method_name in ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
        if method_name not in all_results:
            continue
        d = all_results[method_name]
        short = d.get("latency_short", {})
        long = d.get("latency_long", {})
        tokens = short.get("avg_tokens", NUM_VISUAL)
        short_ms = short.get("mean_ms", 0)
        long_ms = long.get("mean_ms", 0)
        mem = d.get("peak_memory_mb", 0)
        flops_red = d.get("flops_reduction_pct", 0)
        kv = d.get("kv_cache_mb", 0)

        short_speedup = baseline_short / short_ms if short_ms > 0 else 0
        long_speedup = baseline_long / long_ms if long_ms > 0 else 0
        mem_save = (1 - mem / baseline_mem) * 100 if baseline_mem > 0 else 0

        print(f"{method_name:<16} {tokens:>7.0f} {short_ms:>9.1f} {short_speedup:>7.3f}x "
              f"{long_ms:>9.1f} {long_speedup:>7.3f}x {mem:>10.0f} {mem_save:>7.1f}% "
              f"{flops_red:>6.1f}% {kv:>7.1f}")

    print(f"\nResults saved to {output_path}")
