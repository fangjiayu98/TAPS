#!/usr/bin/env python3
"""
Cross-model validation for TAPS-VLM.
Tests on LLaVA-1.5-13B to verify findings generalize beyond 7B.

Key adaptations for 13B (40-layer LLaMA):
- Pruning layers scaled from [18, 26] (32L) to [22, 32] (40L)
- Same proportional depth: 56% and 81%
- PyramidDrop scaled from [8, 16, 24] to [10, 20, 30]
- SparseVLM scaled from [2, 6, 15] to [2, 8, 19]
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

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    generate_with_schedule,
)


# ============================================================================
# Schedule generators for 40-layer model
# ============================================================================

def fastv_schedule_40L(kr, nv=576):
    """FastV: single-shot at layer 2 (same for all model sizes)."""
    return {2: max(1, int(nv * kr))}

def sparsevlm_schedule_40L(kr, nv=576):
    """SparseVLM: progressive at layers [2, 8, 19] (scaled from [2, 6, 15])."""
    final = max(1, int(nv * kr))
    mid = max(final, int(nv * (kr + (1 - kr) * 0.5)))
    early = max(mid, int(nv * (kr + (1 - kr) * 0.75)))
    return {2: early, 8: mid, 19: final}

def pyramiddrop_schedule_40L(kr, nv=576):
    """PyramidDrop: progressive at layers [10, 20, 30] (scaled from [8, 16, 24])."""
    final = max(1, int(nv * kr))
    l30 = final
    l20 = min(nv, max(l30, int(l30 * 2)))
    l10 = min(nv, max(l20, int(l20 * 2)))
    return {10: l10, 20: l20, 30: l30}

def taps_schedule_40L(kr, nv=576):
    """TAPS-VLM: late progressive at layers [22, 32] (scaled from [18, 26])."""
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {22: stage1, 32: final}

def taps_adaptive_schedule_40L(prompt, nv=576, budget_ratio=None):
    """TAPS-VLM adaptive for 40-layer model."""
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[22, 32], budget_ratio=budget_ratio)


METHODS_40L = {
    "baseline": lambda kr, nv: {},
    "fastv": fastv_schedule_40L,
    "sparsevlm": sparsevlm_schedule_40L,
    "pyramiddrop": pyramiddrop_schedule_40L,
    "taps_fixed": taps_schedule_40L,
}


def main():
    logger.info("=" * 60)
    logger.info("TAPS-VLM Cross-Model Validation (LLaVA-1.5-13B)")
    logger.info("=" * 60)

    output_dir = "experiments/cross_model"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "cross_model_13b.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    logger.info("Loading LLaVA-1.5-13B model...")
    model = LLaVATAPSModel(
        "./models/llava-hf/llava-1.5-13b-hf",
        pruning_layers=[22, 32],  # Scaled for 40-layer model
    )

    logger.info("Loading datasets...")
    benchmarks = {}
    for bench in ["pope", "textvqa"]:
        benchmarks[bench] = load_benchmark(bench, max_samples=0)

    # Run key methods at 50% keep ratio
    kr = 0.50
    method_names = ["baseline", "fastv", "pyramiddrop", "taps_fixed"]

    for method_name in method_names:
        key = f"{method_name}@{kr:.2f}"
        if key in all_results:
            logger.info(f"  Skipping {key} (already computed)")
            continue

        logger.info(f"\n--- {method_name} @ {kr:.0%} (13B) ---")
        method_results = {}

        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"  {bench_name}"):
                if method_name == "baseline":
                    schedule = {}
                else:
                    schedule = METHODS_40L[method_name](kr, 576)

                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name=method_name,
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1
                    if total <= 3:
                        logger.error(f"    Error: {e}")

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else 576
            method_results[bench_name] = {
                "accuracy": acc, "avg_tokens": float(avg_tok),
                "total": total, "correct": correct,
            }
            logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total})")

        accs = [method_results[b]["accuracy"] for b in benchmarks if b in method_results]
        all_results[key] = {
            "method": method_name, "keep_ratio": kr, "model": "llava-1.5-13b",
            "avg_accuracy": float(np.mean(accs)),
            "benchmarks": method_results,
        }

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        gc.collect()
        torch.cuda.empty_cache()

    # Also run taps_adaptive with budget constraint
    key = f"taps_adaptive_budget@{kr:.2f}"
    if key not in all_results:
        logger.info(f"\n--- taps_adaptive_budget @ {kr:.0%} (13B) ---")
        method_results = {}

        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"  {bench_name}"):
                schedule = taps_adaptive_schedule_40L(s["question"], 576, budget_ratio=kr)
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name="taps_adaptive_budget",
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1
                    if total <= 3:
                        logger.error(f"    Error: {e}")

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else 576
            method_results[bench_name] = {
                "accuracy": acc, "avg_tokens": float(avg_tok),
                "total": total, "correct": correct,
            }
            logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

        accs = [method_results[b]["accuracy"] for b in benchmarks if b in method_results]
        avg_tok = np.mean([method_results[b]["avg_tokens"] for b in benchmarks if b in method_results])
        all_results[key] = {
            "method": "taps_adaptive_budget", "keep_ratio": kr, "model": "llava-1.5-13b",
            "avg_accuracy": float(np.mean(accs)), "avg_tokens": float(avg_tok),
            "benchmarks": method_results,
        }

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

    # Print summary
    print("\n" + "=" * 80)
    print("CROSS-MODEL VALIDATION SUMMARY (LLaVA-1.5-13B)")
    print("=" * 80)
    print(f"\n{'Method':<22} {'POPE':>8} {'TextVQA':>8} {'Avg':>8} {'Tokens':>7}")
    print("-" * 60)
    for key in sorted(all_results.keys()):
        d = all_results[key]
        b = d.get("benchmarks", {})
        pope = b.get("pope", {}).get("accuracy", 0)
        tvqa = b.get("textvqa", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", 0)
        tok = d.get("avg_tokens", d.get("benchmarks", {}).get("pope", {}).get("avg_tokens", 576))
        print(f"  {key:<20} {pope:>7.1f}% {tvqa:>7.1f}% {avg:>7.1f}% {tok:>6.0f}")

    logger.info(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
