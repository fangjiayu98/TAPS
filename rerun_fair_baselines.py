#!/usr/bin/env python3
"""Re-run FastV and SparseVLM with fair comparison (no TAPS-specific features).

After fixing ProgressivePruner to support use_context_distill=False and
use_accumulated_importance=False, this script re-evaluates FastV and SparseVLM
using only vanilla attention-based importance (matching their original papers).

Updates: experiments/multi_ratio/multi_ratio_results.json (fair_ prefix)
         experiments/fair_baselines/fair_comparison.json
"""

import os, sys, json, torch, gc
import numpy as np
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

from run_multi_ratio import (
    fastv_schedule, sparsevlm_schedule, pyramiddrop_schedule, taps_schedule,
    generate_with_schedule, load_benchmark, check_answer, max_tokens_for_benchmark,
)
from src.models.llava_taps_integration import LLaVATAPSModel


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=0, help="0 = full dataset")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.50])
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench"])
    parser.add_argument("--output_dir", default="experiments/fair_baselines")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "fair_comparison.json")

    # Load existing results if any
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    logger.info("Loading model...")
    model = LLaVATAPSModel("./models/llava-hf/llava-1.5-7b-hf")

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in args.benchmarks:
        samples = load_benchmark(bench, args.max_samples)
        benchmark_data[bench] = samples

    # Methods to re-run with fair comparison
    methods_to_test = {
        "fastv_fair": fastv_schedule,       # No context distill, no accumulated importance
        "sparsevlm_fair": sparsevlm_schedule,
        "fastv_unfair": fastv_schedule,     # With TAPS features (for comparison)
        "sparsevlm_unfair": sparsevlm_schedule,
    }

    for kr in args.ratios:
        logger.info(f"\n{'='*60}")
        logger.info(f"KEEP RATIO = {kr:.0%} ({int(576*kr)} tokens)")
        logger.info(f"{'='*60}")

        for method_label, schedule_fn in methods_to_test.items():
            key = f"{method_label}@{kr:.2f}"
            if key in all_results:
                logger.info(f"  Skipping {key} (already computed)")
                continue

            # Determine if this should use TAPS features
            # "fair" variants use vanilla pruning, "unfair" use TAPS extras
            if "_fair" in method_label:
                effective_method = method_label  # Will NOT start with "taps" → no TAPS features
            else:
                effective_method = "taps_" + method_label  # Forces TAPS features on

            logger.info(f"\n--- {method_label} (effective_method={effective_method}) ---")

            method_results = {}
            for bench in args.benchmarks:
                samples = benchmark_data[bench]
                correct = 0
                total = 0
                token_counts = []
                max_tok = max_tokens_for_benchmark(bench)

                for s in tqdm(samples, desc=f"  {bench}"):
                    schedule = schedule_fn(kr, 576)
                    try:
                        result = generate_with_schedule(
                            model, s["image"], s["question"],
                            schedule=schedule, max_new_tokens=max_tok,
                            method_name=effective_method,
                        )
                        if check_answer(result["answer"], s["answer"], bench):
                            correct += 1
                        total += 1
                        token_counts.append(result["kept_tokens"])
                    except Exception as e:
                        total += 1
                        if total <= 3:
                            logger.error(f"    Error: {e}")

                acc = correct / max(1, total) * 100
                avg_tok = np.mean(token_counts) if token_counts else 576
                method_results[bench] = {
                    "accuracy": acc, "avg_tokens": float(avg_tok),
                    "total": total, "correct": correct,
                }
                logger.info(f"  {bench}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

            accs = [method_results[b]["accuracy"] for b in args.benchmarks if b in method_results]
            avg_acc = np.mean(accs) if accs else 0
            avg_tok = np.mean([method_results[b]["avg_tokens"] for b in args.benchmarks if b in method_results])

            all_results[key] = {
                "method": method_label,
                "keep_ratio": kr,
                "avg_accuracy": float(avg_acc),
                "avg_tokens": float(avg_tok),
                "benchmarks": method_results,
                "fair_comparison": "_fair" in method_label,
            }

            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)
            logger.info(f"  Average: {avg_acc:.2f}%, tokens: {avg_tok:.0f}")

            gc.collect()
            torch.cuda.empty_cache()

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("FAIR vs UNFAIR COMPARISON SUMMARY")
    logger.info("=" * 70)
    for kr in args.ratios:
        logger.info(f"\nKeep ratio = {kr:.0%}:")
        for base_method in ["fastv", "sparsevlm"]:
            fair_key = f"{base_method}_fair@{kr:.2f}"
            unfair_key = f"{base_method}_unfair@{kr:.2f}"
            fair_acc = all_results.get(fair_key, {}).get("avg_accuracy", 0)
            unfair_acc = all_results.get(unfair_key, {}).get("avg_accuracy", 0)
            delta = fair_acc - unfair_acc
            logger.info(f"  {base_method}: fair={fair_acc:.1f}% vs unfair={unfair_acc:.1f}% (delta={delta:+.1f}%)")

    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
