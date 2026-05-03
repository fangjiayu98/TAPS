#!/usr/bin/env python3
"""
Bootstrap Confidence Interval Computation for TAPS-VLM.

Evaluates key methods and saves per-sample predictions, then computes
95% bootstrap confidence intervals for accuracy differences.

Two modes:
  1. --run_eval: Run evaluation, save per-sample predictions to JSON
  2. --compute_ci: Compute bootstrap CIs from saved predictions

Usage:
  python compute_bootstrap_ci.py --run_eval --benchmarks pope textvqa mmbench gqa
  python compute_bootstrap_ci.py --compute_ci
  python compute_bootstrap_ci.py --run_eval --compute_ci  # Both
"""

import os, sys, json, time, torch, gc
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    generate_with_schedule, BENCHMARK_PROMPT_PREFIX,
    taps_schedule, taps_adaptive_schedule,
    fastv_schedule, pyramiddrop_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

NUM_VISUAL = 576

# Methods to evaluate for bootstrap CI
METHODS_FOR_CI = {
    "baseline": lambda s, kr: {},
    "pyramiddrop": lambda s, kr: pyramiddrop_schedule(kr, NUM_VISUAL),
    "taps_fixed": lambda s, kr: taps_schedule(kr, NUM_VISUAL),
    "taps_adaptive": lambda s, kr: taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=kr),
}


def run_evaluation_with_predictions(model, benchmark_data, keep_ratio, output_dir):
    """Run evaluation and save per-sample predictions."""
    predictions_path = os.path.join(output_dir, "per_sample_predictions.json")

    if os.path.exists(predictions_path):
        with open(predictions_path) as f:
            all_predictions = json.load(f)
    else:
        all_predictions = {}

    for method_name, schedule_fn in METHODS_FOR_CI.items():
        for bench, samples in benchmark_data.items():
            pred_key = f"{method_name}__{bench}"
            if pred_key in all_predictions:
                existing = all_predictions[pred_key]
                if len(existing.get("predictions", [])) >= len(samples):
                    logger.info(f"Skipping {pred_key} (already done)")
                    continue

            logger.info(f"\n--- {method_name}/{bench} ({len(samples)} samples) ---")
            max_tok = max_tokens_for_benchmark(bench)
            predictions = []

            prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench, "")
            for idx, s in enumerate(tqdm(samples, desc=f"{method_name}/{bench}", leave=False)):
                try:
                    schedule = schedule_fn(s, keep_ratio)
                    question = prompt_prefix + s["question"]
                    result = generate_with_schedule(
                        model, s["image"], question,
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name=method_name,
                    )
                    is_correct = check_answer(result["answer"], s["answer"], bench)
                    predictions.append({
                        "idx": idx,
                        "correct": bool(is_correct),
                        "kept_tokens": result["kept_tokens"],
                    })
                except Exception as e:
                    predictions.append({
                        "idx": idx,
                        "correct": False,
                        "kept_tokens": 0,
                        "error": str(e),
                    })

            accuracy = sum(1 for p in predictions if p["correct"]) / max(len(predictions), 1) * 100
            avg_tokens = np.mean([p["kept_tokens"] for p in predictions if p["kept_tokens"] > 0])

            all_predictions[pred_key] = {
                "method": method_name,
                "benchmark": bench,
                "keep_ratio": keep_ratio,
                "accuracy": accuracy,
                "avg_tokens": float(avg_tokens),
                "n_samples": len(predictions),
                "predictions": predictions,
            }
            logger.info(f"  {method_name}/{bench}: {accuracy:.2f}% ({len(predictions)} samples)")

            with open(predictions_path, "w") as f:
                json.dump(all_predictions, f, indent=2)
            gc.collect(); torch.cuda.empty_cache()

    return all_predictions


def compute_bootstrap_ci(all_predictions, output_dir, n_bootstrap=10000, ci_level=0.95):
    """Compute bootstrap confidence intervals from per-sample predictions."""
    ci_path = os.path.join(output_dir, "bootstrap_ci_results.json")
    ci_results = {}

    alpha = 1 - ci_level
    rng = np.random.RandomState(42)

    # Group by benchmark
    benchmarks = set()
    methods = set()
    for key in all_predictions:
        parts = key.split("__")
        if len(parts) == 2:
            methods.add(parts[0])
            benchmarks.add(parts[1])

    for bench in sorted(benchmarks):
        logger.info(f"\n=== Bootstrap CI for {bench} ===")
        bench_results = {}

        for method in sorted(methods):
            pred_key = f"{method}__{bench}"
            if pred_key not in all_predictions:
                continue

            preds = all_predictions[pred_key]["predictions"]
            correct_arr = np.array([p["correct"] for p in preds], dtype=float)
            n = len(correct_arr)

            if n == 0:
                continue

            # Point estimate
            point_acc = correct_arr.mean() * 100

            # Bootstrap
            boot_accs = []
            for _ in range(n_bootstrap):
                indices = rng.randint(0, n, size=n)
                boot_acc = correct_arr[indices].mean() * 100
                boot_accs.append(boot_acc)

            boot_accs = np.array(boot_accs)
            ci_low = np.percentile(boot_accs, alpha / 2 * 100)
            ci_high = np.percentile(boot_accs, (1 - alpha / 2) * 100)
            boot_std = boot_accs.std()

            bench_results[method] = {
                "accuracy": point_acc,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "ci_width": float(ci_high - ci_low),
                "bootstrap_std": float(boot_std),
                "n_samples": n,
                "n_bootstrap": n_bootstrap,
            }
            logger.info(f"  {method}: {point_acc:.2f}% [{ci_low:.2f}, {ci_high:.2f}]")

        # Pairwise comparisons
        comparisons = {}
        method_list = sorted(bench_results.keys())
        for i, m1 in enumerate(method_list):
            for m2 in method_list[i+1:]:
                pred_key1 = f"{m1}__{bench}"
                pred_key2 = f"{m2}__{bench}"
                if pred_key1 not in all_predictions or pred_key2 not in all_predictions:
                    continue

                preds1 = all_predictions[pred_key1]["predictions"]
                preds2 = all_predictions[pred_key2]["predictions"]

                # Align by index
                n_common = min(len(preds1), len(preds2))
                c1 = np.array([p["correct"] for p in preds1[:n_common]], dtype=float)
                c2 = np.array([p["correct"] for p in preds2[:n_common]], dtype=float)

                diff_arr = c1 - c2
                point_diff = diff_arr.mean() * 100

                boot_diffs = []
                for _ in range(n_bootstrap):
                    indices = rng.randint(0, n_common, size=n_common)
                    boot_diff = diff_arr[indices].mean() * 100
                    boot_diffs.append(boot_diff)

                boot_diffs = np.array(boot_diffs)
                ci_low = np.percentile(boot_diffs, alpha / 2 * 100)
                ci_high = np.percentile(boot_diffs, (1 - alpha / 2) * 100)
                # p-value: fraction of bootstrap diffs that cross zero
                if point_diff >= 0:
                    p_value = (boot_diffs <= 0).mean()
                else:
                    p_value = (boot_diffs >= 0).mean()

                comparisons[f"{m1}_vs_{m2}"] = {
                    "diff": float(point_diff),
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "p_value": float(p_value),
                    "significant": bool(ci_low > 0 or ci_high < 0),
                }

        ci_results[bench] = {
            "methods": bench_results,
            "comparisons": comparisons,
        }

    with open(ci_path, "w") as f:
        json.dump(ci_results, f, indent=2)
    logger.info(f"\nBootstrap CI results saved to {ci_path}")

    return ci_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bootstrap CI for TAPS-VLM")
    parser.add_argument("--run_eval", action="store_true", help="Run evaluation and save predictions")
    parser.add_argument("--compute_ci", action="store_true", help="Compute bootstrap CIs")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench", "gqa"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--keep_ratio", type=float, default=0.50)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--output_dir", default="experiments/a_conference_supplement/bootstrap_ci")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.run_eval:
        logger.info("Loading model...")
        model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

        logger.info("Loading datasets...")
        benchmark_data = {}
        for bench in args.benchmarks:
            try:
                benchmark_data[bench] = load_benchmark(bench, args.max_samples)
            except Exception as e:
                logger.error(f"Failed to load {bench}: {e}")

        if benchmark_data:
            all_predictions = run_evaluation_with_predictions(
                model, benchmark_data, args.keep_ratio, args.output_dir
            )

    if args.compute_ci:
        predictions_path = os.path.join(args.output_dir, "per_sample_predictions.json")
        if not os.path.exists(predictions_path):
            logger.error(f"No predictions file found at {predictions_path}. Run with --run_eval first.")
            sys.exit(1)

        with open(predictions_path) as f:
            all_predictions = json.load(f)

        ci_results = compute_bootstrap_ci(all_predictions, args.output_dir, args.n_bootstrap)

        # Print summary
        print("\n" + "=" * 100)
        print("BOOTSTRAP 95% CONFIDENCE INTERVALS")
        print("=" * 100)

        for bench, data in ci_results.items():
            print(f"\n--- {bench.upper()} ---")
            print(f"{'Method':<18} {'Accuracy':>10} {'95% CI':>20} {'Width':>8}")
            print("-" * 60)
            for method, stats in data["methods"].items():
                ci_str = f"[{stats['ci_low']:.2f}, {stats['ci_high']:.2f}]"
                print(f"{method:<18} {stats['accuracy']:>9.2f}% {ci_str:>20} {stats['ci_width']:>7.2f}")

            if data.get("comparisons"):
                print(f"\n  Pairwise comparisons:")
                for comp_name, comp in data["comparisons"].items():
                    sig = "*" if comp["significant"] else " "
                    print(f"    {comp_name}: diff={comp['diff']:+.2f}%, "
                          f"CI=[{comp['ci_low']:.2f}, {comp['ci_high']:.2f}], "
                          f"p={comp['p_value']:.4f} {sig}")

    if not args.run_eval and not args.compute_ci:
        print("Specify --run_eval and/or --compute_ci. Use --help for details.")
