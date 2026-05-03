"""
Qwen2-VL + TAPS-VLM Full Evaluation Suite

Evaluates Qwen2-VL-7B-Instruct with TAPS-VLM progressive pruning on:
  POPE, TextVQA, GQA, MMBench, ScienceQA, MME

Also runs efficiency analysis (latency, memory, FLOPs).

Usage:
  python run_qwen2vl_experiments.py \
      --model_path /root/autodl-tmp/models/qwen2-vl-7b \
      --data_dir ./data \
      --output_dir ./experiments/qwen2vl_eval
"""

import os
import sys
import json
import time
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
from typing import Dict, Optional
from collections import defaultdict
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.qwen2vl_taps_integration import Qwen2VLTAPSModel

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reuse evaluation functions and dataset loading from run_full_experiments
# ---------------------------------------------------------------------------
from run_full_experiments import (
    extract_choice,
    evaluate_pope_full,
    evaluate_textvqa_full,
    evaluate_gqa,
    evaluate_mmbench,
    evaluate_scienceqa,
    evaluate_mme,
    load_datasets,
    EVAL_DISPATCH,
)


# ---------------------------------------------------------------------------
# Efficiency Analyzer adapted for Qwen2-VL
# ---------------------------------------------------------------------------

class Qwen2VLEfficiencyAnalyzer:
    """Efficiency analyzer for Qwen2-VL + TAPS-VLM."""

    def __init__(self, model: Qwen2VLTAPSModel):
        self.model = model

    def measure_latency(self, image, question, method="none", num_runs=10, warmup=3):
        """Measure inference latency (ms)."""
        for _ in range(warmup):
            if method == "none":
                self.model.generate_baseline(image, question, max_new_tokens=10)
            else:
                self.model.generate_with_compression(image, question, max_new_tokens=10)

        torch.cuda.synchronize()

        times = []
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if method == "none":
                self.model.generate_baseline(image, question, max_new_tokens=10)
            else:
                self.model.generate_with_compression(image, question, max_new_tokens=10)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)

        return {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
        }

    def measure_memory(self, image, question, method="none"):
        """Measure GPU memory usage (MB)."""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        initial_mem = torch.cuda.memory_allocated() / 1024**2

        if method == "none":
            self.model.generate_baseline(image, question, max_new_tokens=10)
        else:
            self.model.generate_with_compression(image, question, max_new_tokens=10)

        peak_mem = torch.cuda.max_memory_allocated() / 1024**2

        return {
            "initial_mb": float(initial_mem),
            "peak_mb": float(peak_mem),
            "used_mb": float(peak_mem - initial_mem),
        }

    def estimate_flops(self, num_visual_tokens, hidden_dim=3584, num_layers=28):
        """Estimate FLOPs for Qwen2-VL-7B (hidden_dim=3584, 28 layers)."""
        seq_len = num_visual_tokens + 50
        attn_flops = 4 * seq_len * seq_len * hidden_dim * num_layers
        mlp_flops = 8 * seq_len * hidden_dim * hidden_dim * num_layers
        total_flops = attn_flops + mlp_flops
        return {
            "total_gflops": total_flops / 1e9,
            "attn_gflops": attn_flops / 1e9,
            "mlp_gflops": mlp_flops / 1e9,
        }


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------

def run_efficiency_analysis(model, samples, output_dir):
    """Run efficiency analysis for Qwen2-VL."""
    logger.info("\n" + "=" * 60)
    logger.info("Running Qwen2-VL Efficiency Analysis")
    logger.info("=" * 60)

    analyzer = Qwen2VLEfficiencyAnalyzer(model)
    results = {}
    sample = samples[0]

    # Qwen2-VL has variable visual tokens; measure from a real sample
    # Estimate baseline visual token count
    inputs = model._prepare_inputs(sample["image"], sample["question"])
    _, _, num_visual = model._find_visual_range(inputs["input_ids"])
    logger.info(f"  Visual tokens for test sample: {num_visual}")

    # Baseline
    logger.info("\nMeasuring Baseline...")
    baseline_latency = analyzer.measure_latency(sample["image"], sample["question"], "none", num_runs=10)
    baseline_memory = analyzer.measure_memory(sample["image"], sample["question"], "none")
    baseline_flops = analyzer.estimate_flops(num_visual)

    results["baseline"] = {
        "latency": baseline_latency,
        "memory": baseline_memory,
        "flops": baseline_flops,
        "tokens": num_visual,
    }
    logger.info(f"  Latency: {baseline_latency['mean_ms']:.1f}ms, Memory: {baseline_memory['peak_mb']:.0f}MB")

    # TAPS-VLM
    logger.info("\nMeasuring TAPS-VLM...")
    taps_latency = analyzer.measure_latency(sample["image"], sample["question"], "taps_vlm", num_runs=10)
    taps_memory = analyzer.measure_memory(sample["image"], sample["question"], "taps_vlm")

    # Get actual kept tokens from a compression run
    taps_result = model.generate_with_compression(sample["image"], sample["question"], max_new_tokens=10)
    kept_tokens = taps_result.get("kept_tokens", int(num_visual * 0.5))
    taps_flops = analyzer.estimate_flops(kept_tokens)

    results["taps_vlm"] = {
        "latency": taps_latency,
        "memory": taps_memory,
        "flops": taps_flops,
        "tokens": kept_tokens,
        "compression_ratio": taps_result.get("compression_ratio", 0),
        "complexity": taps_result.get("complexity", 0),
    }
    logger.info(f"  Latency: {taps_latency['mean_ms']:.1f}ms, Memory: {taps_memory['peak_mb']:.0f}MB")
    logger.info(f"  Kept tokens: {kept_tokens}/{num_visual}")

    # Comparison
    speedup = baseline_latency["mean_ms"] / max(taps_latency["mean_ms"], 1e-6)
    memory_reduction = (1 - taps_memory["peak_mb"] / max(baseline_memory["peak_mb"], 1)) * 100
    flops_reduction = (1 - taps_flops["total_gflops"] / max(baseline_flops["total_gflops"], 1e-6)) * 100

    results["comparison"] = {
        "speedup": float(speedup),
        "memory_reduction_pct": float(memory_reduction),
        "flops_reduction_pct": float(flops_reduction),
    }

    logger.info(f"\nEfficiency Gains (Qwen2-VL):")
    logger.info(f"  Speedup: {speedup:.2f}x")
    logger.info(f"  Memory Reduction: {memory_reduction:.1f}%")
    logger.info(f"  FLOPs Reduction: {flops_reduction:.1f}%")

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "efficiency_analysis.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_full_evaluation(model, datasets, output_dir):
    """Run full benchmark evaluation on all datasets."""
    logger.info("\n" + "=" * 60)
    logger.info("Running Qwen2-VL Full Dataset Evaluation")
    logger.info("=" * 60)

    eval_results = {}

    for dataset_name, samples in datasets.items():
        logger.info(f"\n--- Evaluating {dataset_name.upper()} ({len(samples)} samples) ---")

        eval_fn = EVAL_DISPATCH.get(dataset_name)
        if eval_fn is None:
            logger.warning(f"  No evaluation function for '{dataset_name}', skipping.")
            continue

        eval_results[dataset_name] = {}

        # Baseline
        logger.info(f"  Method: baseline")
        res = eval_fn(model, samples, "none", f"{dataset_name}/baseline")
        eval_results[dataset_name]["baseline"] = res
        _log_result(dataset_name, "baseline", res)

        # TAPS-VLM
        logger.info(f"  Method: taps_vlm")
        res = eval_fn(model, samples, "taps_vlm", f"{dataset_name}/taps_vlm")
        eval_results[dataset_name]["taps_vlm"] = res
        _log_result(dataset_name, "taps_vlm", res)

        # Save intermediate results after each benchmark
        with open(os.path.join(output_dir, "eval_results_intermediate.json"), "w") as f:
            json.dump(eval_results, f, indent=2)

    return eval_results


def _log_result(dataset_name, method_name, res):
    """Log evaluation results."""
    if dataset_name == "mme":
        logger.info(f"    Accuracy: {res['accuracy']:.1f}% | "
                     f"Perception: {res['perception_score']:.1f} | "
                     f"Cognition: {res['cognition_score']:.1f} | "
                     f"Total Score: {res['total_score']:.1f}")
    elif dataset_name == "pope":
        logger.info(f"    Accuracy: {res['accuracy']:.1f}% | "
                     f"F1: {res.get('f1', 0):.1f}%")
    else:
        logger.info(f"    Accuracy: {res['accuracy']:.1f}%")


def print_summary(results):
    """Print experiment summary table."""
    logger.info("\n" + "=" * 60)
    logger.info("QWEN2-VL EXPERIMENT SUMMARY")
    logger.info("=" * 60)

    if "efficiency" in results:
        eff = results["efficiency"]["comparison"]
        logger.info(f"\nEfficiency:")
        logger.info(f"  Speedup: {eff['speedup']:.2f}x")
        logger.info(f"  Memory Reduction: {eff['memory_reduction_pct']:.1f}%")
        logger.info(f"  FLOPs Reduction: {eff['flops_reduction_pct']:.1f}%")

    if "evaluation" in results:
        logger.info(f"\nBenchmark Results:")
        logger.info(f"  {'Dataset':<12} {'Baseline':>12} {'TAPS-VLM':>12} {'Delta':>10} {'Metric':>12}")
        logger.info(f"  {'-' * 58}")

        for ds, methods in results["evaluation"].items():
            baseline_res = methods.get("baseline", {})
            taps_res = methods.get("taps_vlm", {})

            if ds == "mme":
                bv = baseline_res.get("total_score", 0)
                tv = taps_res.get("total_score", 0)
                delta = tv - bv
                logger.info(f"  {ds:<12} {bv:>12.1f} {tv:>12.1f} {delta:>+10.1f} {'total_score':>12}")
                bp = baseline_res.get("perception_score", 0)
                tp = taps_res.get("perception_score", 0)
                bc = baseline_res.get("cognition_score", 0)
                tc = taps_res.get("cognition_score", 0)
                logger.info(f"    {'perception':<10} {bp:>12.1f} {tp:>12.1f} {tp - bp:>+10.1f}")
                logger.info(f"    {'cognition':<10} {bc:>12.1f} {tc:>12.1f} {tc - bc:>+10.1f}")
            else:
                ba = baseline_res.get("accuracy", 0)
                ta = taps_res.get("accuracy", 0)
                delta = ta - ba
                logger.info(f"  {ds:<12} {ba:>11.1f}% {ta:>11.1f}% {delta:>+10.1f} {'accuracy%':>12}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qwen2-VL + TAPS-VLM Evaluation")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/qwen2-vl-7b",
                        help="Path to Qwen2-VL model")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/qwen2vl_eval")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per dataset (None=full)")
    parser.add_argument("--skip_efficiency", action="store_true",
                        help="Skip efficiency analysis")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Skip full benchmark evaluation")
    parser.add_argument("--benchmarks", type=str, nargs="*", default=None,
                        help="Specific benchmarks to run (e.g., pope textvqa). Default: all")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Setup logging to file
    fh = logging.FileHandler(os.path.join(args.output_dir, "experiment_log.txt"))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    logger.info(f"Starting Qwen2-VL Experiments at {datetime.now()}")
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Output: {args.output_dir}")

    # Load model
    logger.info("\nLoading Qwen2-VL model...")
    model = Qwen2VLTAPSModel(
        model_path=args.model_path,
        device="cuda",
        dtype=torch.float16,
        method="taps_vlm",
        pruning_layers=[16, 24],
        enable_selective_merge=False,
    )

    # Load datasets
    logger.info("\nLoading datasets...")
    datasets = load_datasets(args.data_dir, args.max_samples)

    # Filter to specified benchmarks if requested
    if args.benchmarks:
        datasets = {k: v for k, v in datasets.items() if k in args.benchmarks}
        logger.info(f"  Filtered to benchmarks: {list(datasets.keys())}")

    results = {}

    # 1. Efficiency Analysis
    if not args.skip_efficiency and "pope" in datasets:
        results["efficiency"] = run_efficiency_analysis(
            model, datasets["pope"], args.output_dir
        )

    # 2. Full Evaluation
    if not args.skip_eval:
        results["evaluation"] = run_full_evaluation(model, datasets, args.output_dir)

    # Save all results
    with open(os.path.join(args.output_dir, "full_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print_summary(results)

    logger.info(f"\nResults saved to {args.output_dir}/")
    logger.info(f"Finished at {datetime.now()}")


if __name__ == "__main__":
    main()
