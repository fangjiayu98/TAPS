#!/usr/bin/env python3
"""
TCP Pareto Frontier Analysis — Proves adaptive budgeting beats fixed ratios.

Compares TAPS-adaptive vs TAPS-fixed at multiple budget levels to show that
TCP achieves better accuracy at the same average token count (Pareto optimal).

Also performs complexity-binned analysis: groups samples by TCP complexity
and shows that adaptive allocation provides the biggest gains on mixed-
complexity benchmarks.

Usage:
  python run_pareto_analysis.py
  python run_pareto_analysis.py --benchmarks pope textvqa mmbench
  python run_pareto_analysis.py --budget_ratios 0.25 0.40 0.55 0.70 0.80
"""

import os, sys, json, time, torch, gc
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    generate_with_schedule, taps_schedule, taps_adaptive_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

NUM_VISUAL = 576

# Budget ratios to sweep
DEFAULT_BUDGET_RATIOS = [0.25, 0.35, 0.40, 0.50, 0.55, 0.65, 0.70, 0.80]

# Complexity bins for binned analysis
COMPLEXITY_BINS = [
    (0.0, 0.3, "simple"),
    (0.3, 0.6, "moderate"),
    (0.6, 1.01, "complex"),
]


def run_pareto_sweep(model, benchmark_data, budget_ratios, output_dir):
    """Run both adaptive and fixed methods at multiple budget levels."""
    output_path = os.path.join(output_dir, "pareto_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for kr in budget_ratios:
        for method_type in ["taps_adaptive", "taps_fixed"]:
            key = f"{method_type}@{kr:.2f}"
            if key in all_results:
                logger.info(f"Skipping {key} (already done)")
                continue

            logger.info(f"\n=== {method_type} @ budget_ratio={kr:.2f} ===")
            method_results = {}

            for bench, samples in benchmark_data.items():
                correct = 0
                total = 0
                token_counts = []
                max_tok = max_tokens_for_benchmark(bench)

                for s in tqdm(samples, desc=f"{method_type}@{kr:.0%}/{bench}", leave=False):
                    try:
                        if method_type == "taps_adaptive":
                            schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=kr)
                        else:
                            schedule = taps_schedule(kr, NUM_VISUAL)

                        result = generate_with_schedule(
                            model, s["image"], s["question"],
                            schedule=schedule, max_new_tokens=max_tok,
                            method_name=method_type,
                        )
                        if check_answer(result["answer"], s["answer"], bench):
                            correct += 1
                        total += 1
                        token_counts.append(result["kept_tokens"])
                    except Exception as e:
                        total += 1

                acc = correct / max(1, total) * 100
                avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * kr)
                method_results[bench] = {
                    "accuracy": acc, "total": total, "correct": correct,
                    "avg_tokens": avg_tok,
                }
                logger.info(f"  {bench}: {acc:.2f}%, avg tokens: {avg_tok:.0f}")

            accs = [method_results[b]["accuracy"] for b in benchmark_data if b in method_results]
            toks = [method_results[b]["avg_tokens"] for b in benchmark_data if b in method_results]
            all_results[key] = {
                "method": method_type, "budget_ratio": kr,
                "avg_accuracy": float(np.mean(accs)),
                "avg_tokens": float(np.mean(toks)),
                "benchmarks": method_results,
            }

            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)
            gc.collect(); torch.cuda.empty_cache()

    return all_results


def run_complexity_binned_analysis(model, benchmark_data, output_dir):
    """Analyze adaptive vs fixed performance grouped by task complexity."""
    output_path = os.path.join(output_dir, "complexity_binned_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            existing = json.load(f)
        if existing.get("complete", False):
            logger.info("Complexity binned analysis already complete.")
            return existing

    budget_ratio = 0.50  # Compare at 50% budget
    all_bin_results = {}

    for bench, samples in benchmark_data.items():
        logger.info(f"\n=== Complexity-binned analysis: {bench} ===")

        # Compute complexity for each sample
        sample_complexities = []
        for s in samples:
            c = keyword_predict_complexity(s["question"])
            sample_complexities.append(c)

        # Run both methods and record per-sample results
        max_tok = max_tokens_for_benchmark(bench)
        per_sample = []

        for idx, s in enumerate(tqdm(samples, desc=f"binned/{bench}", leave=False)):
            c = sample_complexities[idx]

            try:
                # Adaptive
                schedule_a = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=budget_ratio)
                result_a = generate_with_schedule(
                    model, s["image"], s["question"],
                    schedule=schedule_a, max_new_tokens=max_tok,
                    method_name="taps_adaptive",
                )
                correct_a = check_answer(result_a["answer"], s["answer"], bench)
                tokens_a = result_a["kept_tokens"]

                # Fixed
                schedule_f = taps_schedule(budget_ratio, NUM_VISUAL)
                result_f = generate_with_schedule(
                    model, s["image"], s["question"],
                    schedule=schedule_f, max_new_tokens=max_tok,
                    method_name="taps_fixed",
                )
                correct_f = check_answer(result_f["answer"], s["answer"], bench)
                tokens_f = result_f["kept_tokens"]

                per_sample.append({
                    "complexity": c,
                    "adaptive_correct": bool(correct_a),
                    "adaptive_tokens": tokens_a,
                    "fixed_correct": bool(correct_f),
                    "fixed_tokens": tokens_f,
                })
            except:
                continue

        # Bin by complexity
        bin_results = {}
        for low, high, label in COMPLEXITY_BINS:
            bin_samples = [ps for ps in per_sample if low <= ps["complexity"] < high]
            if not bin_samples:
                continue
            n = len(bin_samples)
            ada_acc = sum(1 for ps in bin_samples if ps["adaptive_correct"]) / n * 100
            ada_tok = np.mean([ps["adaptive_tokens"] for ps in bin_samples])
            fix_acc = sum(1 for ps in bin_samples if ps["fixed_correct"]) / n * 100
            fix_tok = np.mean([ps["fixed_tokens"] for ps in bin_samples])
            bin_results[label] = {
                "count": n,
                "complexity_range": [low, high],
                "adaptive": {"accuracy": ada_acc, "avg_tokens": float(ada_tok)},
                "fixed": {"accuracy": fix_acc, "avg_tokens": float(fix_tok)},
                "accuracy_delta": ada_acc - fix_acc,
                "token_delta": float(ada_tok - fix_tok),
            }
            logger.info(f"  {label} (n={n}): adaptive={ada_acc:.1f}%/{ada_tok:.0f}tok, "
                        f"fixed={fix_acc:.1f}%/{fix_tok:.0f}tok, delta={ada_acc-fix_acc:+.1f}%")

        all_bin_results[bench] = bin_results

        # Save incrementally
        with open(output_path, "w") as f:
            json.dump({"binned": all_bin_results, "budget_ratio": budget_ratio}, f, indent=2)
        gc.collect(); torch.cuda.empty_cache()

    final = {"binned": all_bin_results, "budget_ratio": budget_ratio, "complete": True}
    with open(output_path, "w") as f:
        json.dump(final, f, indent=2)

    return final


def generate_pareto_plot(all_results, output_dir):
    """Generate Pareto frontier plot."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot generation")
        return

    # Collect data points
    adaptive_points = []
    fixed_points = []
    for key, data in all_results.items():
        if "@" not in key:
            continue
        point = (data["avg_tokens"], data["avg_accuracy"])
        if data["method"] == "taps_adaptive":
            adaptive_points.append(point)
        else:
            fixed_points.append(point)

    if not adaptive_points or not fixed_points:
        return

    adaptive_points.sort()
    fixed_points.sort()

    fig, ax = plt.subplots(figsize=(8, 6))
    ada_x, ada_y = zip(*adaptive_points)
    fix_x, fix_y = zip(*fixed_points)

    ax.plot(ada_x, ada_y, 'o-', color='#e74c3c', linewidth=2, markersize=8, label='TAPS-Adaptive (TCP)')
    ax.plot(fix_x, fix_y, 's--', color='#3498db', linewidth=2, markersize=8, label='TAPS-Fixed')

    ax.set_xlabel("Average Visual Tokens", fontsize=12)
    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Pareto Frontier: Adaptive vs Fixed Token Budget", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    # Annotate budget ratios
    for point in adaptive_points:
        ax.annotate(f"{point[0]:.0f}", (point[0], point[1]),
                   textcoords="offset points", xytext=(5, 5), fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pareto_frontier.png"), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved pareto_frontier.png")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TCP Pareto analysis for TAPS-VLM")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--budget_ratios", nargs="+", type=float, default=DEFAULT_BUDGET_RATIOS)
    parser.add_argument("--output_dir", default="experiments/a_conference_supplement/pareto_analysis")
    parser.add_argument("--skip_binned", action="store_true", help="Skip complexity-binned analysis")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in args.benchmarks:
        try:
            benchmark_data[bench] = load_benchmark(bench, args.max_samples)
        except Exception as e:
            logger.error(f"Failed to load {bench}: {e}")

    if not benchmark_data:
        logger.error("No benchmarks loaded. Exiting.")
        sys.exit(1)

    # Phase 1: Pareto sweep
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 1: PARETO SWEEP")
    logger.info("=" * 70)
    pareto_results = run_pareto_sweep(model, benchmark_data, args.budget_ratios, args.output_dir)

    # Generate plot
    generate_pareto_plot(pareto_results, args.output_dir)

    # Phase 2: Complexity-binned analysis
    if not args.skip_binned:
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: COMPLEXITY-BINNED ANALYSIS")
        logger.info("=" * 70)
        binned_results = run_complexity_binned_analysis(model, benchmark_data, args.output_dir)

    # Print Pareto summary
    print("\n" + "=" * 90)
    print("PARETO FRONTIER SUMMARY")
    print("=" * 90)
    header = f"{'Method':<18} {'Budget':>8} {'Tokens':>8} {'Accuracy':>10}"
    print(header)
    print("-" * 50)

    for kr in sorted(args.budget_ratios):
        for method in ["taps_fixed", "taps_adaptive"]:
            key = f"{method}@{kr:.2f}"
            if key not in pareto_results:
                continue
            d = pareto_results[key]
            print(f"{method:<18} {kr:>7.0%} {d['avg_tokens']:>8.0f} {d['avg_accuracy']:>9.2f}%")
        print()

    print(f"\nResults saved to {args.output_dir}/")
