#!/usr/bin/env python3
"""
Comprehensive A-conference fix script.
Runs all remaining experiments in priority order.

1. Early/mid pruning ablation (skip baseline, it already exists)
2. no_context_distill rerun (after bug fix)
3. Fair baseline comparison (FastV/SparseVLM without TAPS features)
4. Updated taps_adaptive with budget constraints (multi-ratio)
5. Final analysis report
"""

import os, sys, json, time, torch, gc, subprocess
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
    fastv_schedule, sparsevlm_schedule, pyramiddrop_schedule, taps_schedule,
    taps_adaptive_schedule, generate_with_schedule,
    load_benchmark, check_answer, max_tokens_for_benchmark,
)
from run_ablation_actual import (
    generate_ablation, ABLATION_CONFIGS,
)


def run_layer_ablation(model, benchmarks):
    """Run early_pruning and mid_pruning ablation (skip baseline)."""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: Layer position ablation (early_pruning + mid_pruning)")
    logger.info("=" * 60)

    output_path = "experiments/ablation_actual/ablation_results.json"
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    configs_to_run = {}
    for name in ["early_pruning", "mid_pruning"]:
        if name not in all_results or all_results[name].get("benchmarks", {}).get("pope", {}).get("accuracy", -1) < 0:
            configs_to_run[name] = ABLATION_CONFIGS[name]

    if not configs_to_run:
        logger.info("  Already complete, skipping.")
        return

    for config_name, config in configs_to_run.items():
        logger.info(f"\n--- Running {config_name}: {config.get('description', '')} ---")
        config_results = {}
        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)
            errors = 0

            for s in tqdm(samples, desc=f"{config_name}/{bench_name}"):
                try:
                    result = generate_ablation(
                        model, s["image"], s["question"],
                        config=config, max_new_tokens=max_tok,
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    errors += 1
                    total += 1
                    if errors <= 3:
                        logger.error(f"  Error: {e}")

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else 576
            config_results[bench_name] = {
                "accuracy": acc, "total": total, "correct": correct,
                "avg_tokens": float(avg_tok), "errors": errors,
            }
            logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

        all_results[config_name] = {"config": config, "benchmarks": config_results}
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

    logger.info("  Layer ablation complete.")


def run_no_context_distill_rerun(model, benchmarks):
    """Rerun no_context_distill after lambda bug fix."""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: no_context_distill rerun (after bug fix)")
    logger.info("=" * 60)

    output_path = "experiments/ablation_actual/ablation_results.json"
    with open(output_path) as f:
        all_results = json.load(f)

    # Check if already has valid results
    ncd = all_results.get("no_context_distill", {})
    ncd_pope = ncd.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
    if ncd_pope > 0:
        logger.info(f"  Already has valid results (pope={ncd_pope:.1f}%), skipping.")
        return

    config_name = "no_context_distill"
    config = ABLATION_CONFIGS[config_name]
    logger.info(f"  Config: {config.get('description', '')}")

    config_results = {}
    for bench_name, samples in benchmarks.items():
        correct = 0
        total = 0
        token_counts = []
        max_tok = max_tokens_for_benchmark(bench_name)
        errors = 0

        for s in tqdm(samples, desc=f"{config_name}/{bench_name}"):
            try:
                result = generate_ablation(
                    model, s["image"], s["question"],
                    config=config, max_new_tokens=max_tok,
                )
                if check_answer(result["answer"], s["answer"], bench_name):
                    correct += 1
                total += 1
                token_counts.append(result["kept_tokens"])
            except Exception as e:
                errors += 1
                total += 1
                if errors <= 3:
                    logger.error(f"  Error: {e}")

        acc = correct / max(1, total) * 100
        avg_tok = np.mean(token_counts) if token_counts else 576
        config_results[bench_name] = {
            "accuracy": acc, "total": total, "correct": correct,
            "avg_tokens": float(avg_tok), "errors": errors,
        }
        logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}, errors: {errors}")

    all_results[config_name] = {"config": config, "benchmarks": config_results}
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info("  no_context_distill rerun complete.")


def run_fair_baselines(model, benchmarks):
    """Run FastV/SparseVLM with fair comparison (no TAPS features)."""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Fair baseline comparison")
    logger.info("=" * 60)

    output_dir = "experiments/fair_baselines"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "fair_comparison.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    methods = {
        "fastv_fair": ("fastv", fastv_schedule),
        "sparsevlm_fair": ("sparsevlm", sparsevlm_schedule),
    }
    kr = 0.50

    for label, (method_type, schedule_fn) in methods.items():
        key = f"{label}@{kr:.2f}"
        if key in all_results:
            logger.info(f"  Skipping {key} (already computed)")
            continue

        logger.info(f"\n--- {label} (fair: no context distill, no accumulated importance) ---")
        method_results = {}

        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"  {bench_name}"):
                schedule = schedule_fn(kr, 576)
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name=label,  # "fastv_fair" doesn't start with "taps" → fair mode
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
            "method": label, "keep_ratio": kr,
            "avg_accuracy": float(np.mean(accs)),
            "benchmarks": method_results, "fair": True,
        }

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        gc.collect()
        torch.cuda.empty_cache()

    logger.info("  Fair baselines complete.")


def run_taps_adaptive_multi_ratio(model, benchmarks):
    """Run taps_adaptive with budget constraints at multiple ratios."""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: TAPS-adaptive with budget constraints (multi-ratio)")
    logger.info("=" * 60)

    output_path = "experiments/multi_ratio/multi_ratio_results.json"
    with open(output_path) as f:
        all_results = json.load(f)

    ratios = [0.35, 0.50, 0.65]
    for kr in ratios:
        key = f"taps_adaptive_budget@{kr:.2f}"
        if key in all_results:
            logger.info(f"  Skipping {key} (already computed)")
            continue

        logger.info(f"\n--- taps_adaptive_budget @ {kr:.0%} ---")
        method_results = {}

        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"  {bench_name}"):
                schedule = taps_adaptive_schedule(s["question"], 576, budget_ratio=kr)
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
            "method": "taps_adaptive_budget", "keep_ratio": kr,
            "avg_accuracy": float(np.mean(accs)), "avg_tokens": float(avg_tok),
            "benchmarks": method_results,
        }

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        gc.collect()
        torch.cuda.empty_cache()

    logger.info("  TAPS-adaptive multi-ratio complete.")


def main():
    logger.info("=" * 60)
    logger.info("TAPS-VLM A-Conference Comprehensive Fix")
    logger.info("=" * 60)

    logger.info("\nLoading model...")
    model = LLaVATAPSModel("./models/llava-hf/llava-1.5-7b-hf")

    logger.info("Loading datasets...")
    benchmarks_pope_tvqa = {}
    for bench in ["pope", "textvqa"]:
        samples = load_benchmark(bench, max_samples=0)
        benchmarks_pope_tvqa[bench] = samples

    benchmarks_all = dict(benchmarks_pope_tvqa)
    mmbench_samples = load_benchmark("mmbench", max_samples=0)
    benchmarks_all["mmbench"] = mmbench_samples

    # Step 1: Layer position ablation
    run_layer_ablation(model, benchmarks_pope_tvqa)
    gc.collect(); torch.cuda.empty_cache()

    # Step 2: no_context_distill rerun
    run_no_context_distill_rerun(model, benchmarks_pope_tvqa)
    gc.collect(); torch.cuda.empty_cache()

    # Step 3: Fair baseline comparison
    run_fair_baselines(model, benchmarks_pope_tvqa)
    gc.collect(); torch.cuda.empty_cache()

    # Step 4: TAPS-adaptive with budget constraints
    run_taps_adaptive_multi_ratio(model, benchmarks_all)
    gc.collect(); torch.cuda.empty_cache()

    # Step 5: Final analysis
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Final analysis")
    logger.info("=" * 60)

    subprocess.run(["python", "generate_final_analysis.py"], check=False)

    logger.info("\n" + "=" * 60)
    logger.info("ALL A-CONFERENCE FIXES COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
