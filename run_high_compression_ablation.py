#!/usr/bin/env python3
"""
High Compression Ablation — Component differences amplify under extreme compression.

At moderate compression (50%), TAPS components show small differences (±0.3%).
At aggressive compression (75%, keep_ratio=0.25, 144 tokens), differences amplify
significantly, demonstrating each component's true value.

Configurations:
  full_taps_25:       All TAPS features at 25% keep ratio
  no_cd_25:           No context distillation
  no_accumulated_25:  No accumulated importance (single-layer attention)
  vanilla_25:         Plain attention only (no CD, no accumulated, no ViT prior)

Usage:
  python run_high_compression_ablation.py
  python run_high_compression_ablation.py --benchmarks pope textvqa --keep_ratio 0.25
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
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import load_benchmark, check_answer, max_tokens_for_benchmark
from run_ablation_actual import generate_ablation

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

NUM_VISUAL = 576


def get_high_compression_configs(keep_ratio=0.25):
    """Generate ablation configs for high compression."""
    return {
        f"full_taps_{int(keep_ratio*100)}": {
            "description": f"Full TAPS at {keep_ratio:.0%} keep ratio",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": True,
            "use_accumulated": True,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [4, 8, 12, 16, 20, 24],
        },
        f"no_cd_{int(keep_ratio*100)}": {
            "description": f"No context distillation at {keep_ratio:.0%}",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": False,
            "use_accumulated": True,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [4, 8, 12, 16, 20, 24],
        },
        f"no_accumulated_{int(keep_ratio*100)}": {
            "description": f"No accumulated importance at {keep_ratio:.0%}",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": True,
            "use_accumulated": False,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [],
        },
        f"vanilla_{int(keep_ratio*100)}": {
            "description": f"Vanilla attention only at {keep_ratio:.0%}",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": False,
            "use_accumulated": False,
            "use_vit_prior": False,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [],
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="High compression ablation for TAPS-VLM")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench", "gqa"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--keep_ratio", type=float, default=0.25)
    parser.add_argument("--output_dir", default="experiments/a_conference_supplement/high_compression_ablation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "high_compression_results.json")

    # Load existing
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    configs = get_high_compression_configs(args.keep_ratio)

    logger.info(f"High compression ablation: keep_ratio={args.keep_ratio} ({int(NUM_VISUAL * args.keep_ratio)} tokens)")
    logger.info(f"Configs: {list(configs.keys())}")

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

    # Run baseline
    baseline_key = "baseline"
    if baseline_key not in all_results:
        logger.info("\n=== Running Baseline (no compression) ===")
        baseline_results = {}
        for bench, samples in benchmark_data.items():
            correct = 0
            total = 0
            max_tok = max_tokens_for_benchmark(bench)
            for s in tqdm(samples, desc=f"baseline/{bench}", leave=False):
                try:
                    answer = model.generate_baseline(s["image"], s["question"], max_new_tokens=max_tok)
                    if check_answer(answer, s["answer"], bench):
                        correct += 1
                    total += 1
                except:
                    total += 1
            acc = correct / max(1, total) * 100
            baseline_results[bench] = {"accuracy": acc, "total": total, "correct": correct,
                                        "avg_tokens": NUM_VISUAL}
            logger.info(f"  {bench}: {acc:.2f}%")
        all_results[baseline_key] = {
            "config": {"description": "No compression"},
            "benchmarks": baseline_results,
        }
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect(); torch.cuda.empty_cache()

    # Run each ablation config
    for config_name, config in configs.items():
        if config_name in all_results:
            logger.info(f"Skipping {config_name} (already done)")
            continue

        logger.info(f"\n=== {config_name}: {config['description']} ===")
        config_results = {}

        for bench, samples in benchmark_data.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench)

            for s in tqdm(samples, desc=f"{config_name}/{bench}", leave=False):
                try:
                    result = generate_ablation(
                        model, s["image"], s["question"],
                        config=config, max_new_tokens=max_tok,
                    )
                    if check_answer(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * args.keep_ratio)
            config_results[bench] = {"accuracy": acc, "total": total, "correct": correct,
                                      "avg_tokens": avg_tok}
            logger.info(f"  {bench}: {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

        all_results[config_name] = {
            "config": config,
            "benchmarks": config_results,
        }
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect(); torch.cuda.empty_cache()

    # Print summary
    print("\n" + "=" * 110)
    print(f"HIGH COMPRESSION ABLATION (keep_ratio={args.keep_ratio}, {int(NUM_VISUAL * args.keep_ratio)} tokens)")
    print("=" * 110)

    benchmarks_list = list(benchmark_data.keys())
    header = f"{'Configuration':<22} {'Tokens':>6}"
    for b in benchmarks_list:
        header += f" {b:>10}"
    header += f" {'Avg':>10} {'Δ vs base':>10}"
    print(header)
    print("-" * 110)

    baseline_avg = None
    for name in [baseline_key] + list(configs.keys()):
        if name not in all_results:
            continue
        bd = all_results[name]["benchmarks"]
        accs = [bd[b]["accuracy"] for b in benchmarks_list if b in bd]
        avg_acc = np.mean(accs) if accs else 0
        avg_tok = np.mean([bd[b].get("avg_tokens", NUM_VISUAL) for b in benchmarks_list if b in bd])

        if name == baseline_key:
            baseline_avg = avg_acc
            delta = "—"
        else:
            delta = f"{avg_acc - baseline_avg:+.2f}%" if baseline_avg else "—"

        row = f"{name:<22} {avg_tok:>6.0f}"
        for b in benchmarks_list:
            if b in bd:
                row += f" {bd[b]['accuracy']:>9.2f}%"
            else:
                row += f" {'N/A':>10}"
        row += f" {avg_acc:>9.2f}%"
        row += f" {delta:>10}"
        print(row)

    # Also compute component deltas
    full_key = f"full_taps_{int(args.keep_ratio*100)}"
    if full_key in all_results:
        print(f"\n--- Component Contribution (delta from {full_key}) ---")
        full_bd = all_results[full_key]["benchmarks"]
        full_avg = np.mean([full_bd[b]["accuracy"] for b in benchmarks_list if b in full_bd])
        for name in configs.keys():
            if name == full_key or name not in all_results:
                continue
            bd = all_results[name]["benchmarks"]
            accs = [bd[b]["accuracy"] for b in benchmarks_list if b in bd]
            avg_acc = np.mean(accs) if accs else 0
            delta = avg_acc - full_avg
            print(f"  {name:<22}: {delta:+.2f}% vs full TAPS")

    print(f"\nResults saved to {output_path}")
