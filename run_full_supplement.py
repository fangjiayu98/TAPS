#!/usr/bin/env python3
"""
TAPS-VLM: Complete A-Conference Supplementary Experiments
==========================================================

This script runs ALL remaining supplementary experiments needed for A-conference
(AAAI/CVPR/NeurIPS) submission. It is designed to:
  - Skip already-completed experiments (checks for existing JSON result files)
  - Save results incrementally (safe to interrupt and resume)
  - Handle GPU memory carefully (gc + empty_cache between experiments)
  - Generate both raw JSON results and paper-ready summaries

Experiments:
  1. Bootstrap Confidence Intervals — statistical rigor for key results
  2. High Compression Ablation (25% keep) — amplified component differences
  3. Pareto Frontier — TAPS adaptive vs fixed across 8 keep ratios
  4. Efficiency Profiling — latency/FLOPs/memory for all methods
  5. Task-Type Analysis — per-category accuracy breakdown (POPE: yes/no, etc.)
  6. Cross-Model Scaling — 13B validation on all benchmarks
  7. Multi-Seed Robustness — 3 seeds for variance estimation
  8. TCP Adaptive Behavior Visualization — demonstrate task-awareness
  9. Qualitative Case Analysis — success/failure examples with analysis
  10. Comprehensive Compression Curves — fine-grained ratio sweep

Usage:
  python run_full_supplement.py                      # Run all experiments
  python run_full_supplement.py --phase 1            # Bootstrap CI only
  python run_full_supplement.py --experiments 1 2 5   # Specific experiments
  python run_full_supplement.py --skip 6 7           # Skip certain experiments
"""

import os, sys, json, time, torch, gc, random
import numpy as np
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "src")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import logging
OUTPUT_BASE = "experiments/supplement_v3"
os.makedirs(OUTPUT_BASE, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUTPUT_BASE, "supplement_v3.log"), mode="a"),
    ]
)
logger = logging.getLogger("supplement_v3")

# ============================================================================
# Configuration
# ============================================================================

MODEL_PATH_7B = "./models/llava-hf/llava-1.5-7b-hf"
MODEL_PATH_13B = "./models/llava-hf/llava-1.5-13b-hf"
NUM_VISUAL = 576
DEFAULT_BENCHMARKS = ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]

# Reuse existing infrastructure
from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    generate_with_schedule,
    fastv_schedule, sparsevlm_schedule, pyramiddrop_schedule,
    taps_schedule, taps_adaptive_schedule,
    METHODS,
)
from run_ablation_actual import generate_ablation


def save_json(data, path):
    """Atomically save JSON (write to temp then rename)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.rename(tmp, path)
    logger.info(f"  Saved: {path}")


def load_json(path):
    """Load JSON if exists, else return empty dict."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# Experiment 1: Bootstrap Confidence Intervals
# ============================================================================

def exp1_bootstrap_ci(model, benchmark_data, output_dir):
    """Compute bootstrap 95% confidence intervals for all methods."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 1: Bootstrap Confidence Intervals")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "bootstrap_ci_results.json")
    existing = load_json(output_path)

    keep_ratio = 0.50
    n_bootstrap = 1000
    methods_to_test = ["baseline", "fastv", "pyramiddrop", "taps_fixed", "taps_adaptive"]

    # First collect per-sample correct/incorrect for each method × benchmark
    for method_name in methods_to_test:
        for bench_name, samples in benchmark_data.items():
            key = f"{method_name}_{bench_name}"
            if key in existing and "ci_lower" in existing[key]:
                logger.info(f"  Skipping {key} (already done)")
                continue

            logger.info(f"  Running {method_name} on {bench_name} ({len(samples)} samples)...")
            correct_flags = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"{method_name}/{bench_name}", leave=False):
                if method_name == "baseline":
                    schedule = {}
                elif method_name == "taps_adaptive":
                    schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
                elif method_name in METHODS:
                    schedule = METHODS[method_name](keep_ratio, NUM_VISUAL)
                else:
                    continue

                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name=method_name,
                    )
                    is_correct = check_answer(result["answer"], s["answer"], bench_name)
                    correct_flags.append(1 if is_correct else 0)
                except Exception as e:
                    correct_flags.append(0)

            # Bootstrap
            correct_arr = np.array(correct_flags)
            accuracy = correct_arr.mean() * 100
            bootstrap_accs = []
            rng = np.random.RandomState(42)
            for _ in range(n_bootstrap):
                boot_sample = rng.choice(correct_arr, size=len(correct_arr), replace=True)
                bootstrap_accs.append(boot_sample.mean() * 100)

            bootstrap_accs = np.array(bootstrap_accs)
            ci_lower = float(np.percentile(bootstrap_accs, 2.5))
            ci_upper = float(np.percentile(bootstrap_accs, 97.5))
            std = float(np.std(bootstrap_accs))

            existing[key] = {
                "method": method_name,
                "benchmark": bench_name,
                "accuracy": float(accuracy),
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "std": std,
                "n_samples": len(correct_flags),
                "n_bootstrap": n_bootstrap,
                "n_correct": int(correct_arr.sum()),
            }
            save_json(existing, output_path)
            logger.info(f"    {bench_name}: {accuracy:.2f}% [{ci_lower:.2f}, {ci_upper:.2f}] (±{std:.2f})")

    # Print summary table
    print("\n" + "=" * 100)
    print("BOOTSTRAP CI SUMMARY (95% CI)")
    print("=" * 100)
    benchmarks = list(benchmark_data.keys())
    header = f"{'Method':<16}"
    for b in benchmarks:
        header += f" {b:>18}"
    print(header)
    print("-" * 100)
    for method in methods_to_test:
        row = f"{method:<16}"
        for b in benchmarks:
            key = f"{method}_{b}"
            if key in existing:
                d = existing[key]
                row += f" {d['accuracy']:.1f}±{d['std']:.1f}"
            else:
                row += f" {'N/A':>18}"
        print(row)

    return existing


# ============================================================================
# Experiment 2: High Compression Ablation
# ============================================================================

def exp2_high_compression_ablation(model, benchmark_data, output_dir):
    """Test components under aggressive compression (25% keep = 144 tokens)."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 2: High Compression Ablation (25% keep)")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "high_compression_ablation.json")
    existing = load_json(output_path)

    keep_ratio = 0.25
    configs = {
        "full_taps": {
            "description": "Full TAPS at 25% keep",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": True,
            "use_accumulated": True,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [4, 8, 12, 16, 20, 24],
        },
        "no_context_distill": {
            "description": "No context distillation at 25%",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": False,
            "use_accumulated": True,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [4, 8, 12, 16, 20, 24],
        },
        "no_accumulated": {
            "description": "No accumulated importance at 25%",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": True,
            "use_accumulated": False,
            "use_vit_prior": True,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [],
        },
        "no_vit_prior": {
            "description": "No ViT prior at 25%",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": True,
            "use_accumulated": True,
            "use_vit_prior": False,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [4, 8, 12, 16, 20, 24],
        },
        "vanilla_attn_only": {
            "description": "Vanilla attention only at 25%",
            "use_tcp": False,
            "fixed_keep_ratio": keep_ratio,
            "use_context_distill": False,
            "use_accumulated": False,
            "use_vit_prior": False,
            "pruning_layers": [18, 26],
            "importance_sample_layers": [],
        },
    }

    # Run baseline if not done
    if "baseline" not in existing:
        logger.info("  Running baseline...")
        baseline_results = {}
        for bench, samples in benchmark_data.items():
            correct, total = 0, 0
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
            baseline_results[bench] = {"accuracy": acc, "total": total, "correct": correct}
            logger.info(f"    {bench}: {acc:.2f}%")
        existing["baseline"] = {"benchmarks": baseline_results, "tokens": NUM_VISUAL}
        save_json(existing, output_path)

    # Run each config
    for config_name, config in configs.items():
        if config_name in existing:
            logger.info(f"  Skipping {config_name} (already done)")
            continue

        logger.info(f"  Running {config_name}: {config['description']}")
        config_results = {}
        for bench, samples in benchmark_data.items():
            correct, total, token_counts = 0, 0, []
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
                except:
                    total += 1
            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * keep_ratio)
            config_results[bench] = {"accuracy": acc, "total": total, "correct": correct, "avg_tokens": avg_tok}
            logger.info(f"    {bench}: {acc:.2f}% (tokens: {avg_tok:.0f})")
        existing[config_name] = {"benchmarks": config_results, "config": config}
        save_json(existing, output_path)
        cleanup_gpu()

    return existing


# ============================================================================
# Experiment 3: Pareto Frontier Analysis
# ============================================================================

def exp3_pareto_frontier(model, benchmark_data, output_dir):
    """Pareto analysis: TAPS adaptive vs fixed vs baselines across 8 ratios."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 3: Pareto Frontier Analysis")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "pareto_results.json")
    existing = load_json(output_path)

    keep_ratios = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    methods = {
        "taps_fixed": taps_schedule,
        "taps_adaptive": None,  # handled separately
        "pyramiddrop": pyramiddrop_schedule,
        "fastv": fastv_schedule,
    }

    # Use POPE and TextVQA for Pareto (main benchmarks)
    pareto_benchmarks = ["pope", "textvqa", "mmbench"]
    pareto_data = {b: benchmark_data[b] for b in pareto_benchmarks if b in benchmark_data}

    for kr in keep_ratios:
        for method_name in methods:
            for bench_name, samples in pareto_data.items():
                key = f"{method_name}@{kr:.2f}_{bench_name}"
                if key in existing:
                    logger.info(f"  Skipping {key}")
                    continue

                logger.info(f"  {method_name}@{kr:.0%} on {bench_name}...")
                correct, total, token_counts = 0, 0, []
                max_tok = max_tokens_for_benchmark(bench_name)

                for s in tqdm(samples, desc=f"{method_name}@{kr:.0%}/{bench_name}", leave=False):
                    if method_name == "taps_adaptive":
                        schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=kr)
                    else:
                        schedule = methods[method_name](kr, NUM_VISUAL)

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
                    except:
                        total += 1

                acc = correct / max(1, total) * 100
                avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * kr)
                existing[key] = {
                    "method": method_name, "keep_ratio": kr, "benchmark": bench_name,
                    "accuracy": acc, "avg_tokens": avg_tok,
                    "total": total, "correct": correct,
                }
                save_json(existing, output_path)
                logger.info(f"    {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

    return existing


# ============================================================================
# Experiment 4: Efficiency Profiling
# ============================================================================

def exp4_efficiency_profiling(model, benchmark_data, output_dir):
    """Profile latency, FLOPs, and memory for all methods."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 4: Efficiency Profiling")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "efficiency_results.json")
    existing = load_json(output_path)

    if existing and len(existing) >= 5:
        logger.info("  Efficiency profiling already done, skipping.")
        return existing

    # Use POPE samples for profiling (consistent, quick)
    pope_samples = benchmark_data.get("pope", [])[:100]
    if not pope_samples:
        logger.warning("  No POPE samples for profiling. Skipping.")
        return existing

    methods_to_profile = {
        "baseline": {},
        "fastv_50": fastv_schedule(0.50, NUM_VISUAL),
        "pyramiddrop_50": pyramiddrop_schedule(0.50, NUM_VISUAL),
        "taps_fixed_50": taps_schedule(0.50, NUM_VISUAL),
        "taps_adaptive": None,  # per-sample
    }

    num_warmup = 10
    num_measure = 50

    for method_name, schedule_or_none in methods_to_profile.items():
        if method_name in existing:
            logger.info(f"  Skipping {method_name} (already done)")
            continue

        logger.info(f"  Profiling {method_name}...")

        # Warmup
        for i in range(min(num_warmup, len(pope_samples))):
            s = pope_samples[i]
            if method_name == "baseline":
                schedule = {}
            elif method_name == "taps_adaptive":
                schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=0.50)
            else:
                schedule = schedule_or_none
            try:
                generate_with_schedule(model, s["image"], s["question"],
                                       schedule=schedule, max_new_tokens=5, method_name=method_name)
            except:
                pass

        torch.cuda.synchronize()

        # Measure
        latencies = []
        peak_memories = []
        for i in range(min(num_measure, len(pope_samples))):
            s = pope_samples[i]
            if method_name == "baseline":
                schedule = {}
            elif method_name == "taps_adaptive":
                schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=0.50)
            else:
                schedule = schedule_or_none

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            try:
                generate_with_schedule(model, s["image"], s["question"],
                                       schedule=schedule, max_new_tokens=5, method_name=method_name)
            except:
                continue

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms
            peak_memories.append(torch.cuda.max_memory_allocated() / 1024**3)  # GB

        if latencies:
            existing[method_name] = {
                "mean_latency_ms": float(np.mean(latencies)),
                "std_latency_ms": float(np.std(latencies)),
                "median_latency_ms": float(np.median(latencies)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
                "mean_peak_memory_gb": float(np.mean(peak_memories)),
                "num_samples": len(latencies),
            }
            save_json(existing, output_path)
            logger.info(f"    Latency: {np.mean(latencies):.1f}±{np.std(latencies):.1f}ms, "
                        f"Memory: {np.mean(peak_memories):.2f}GB")

    # Compute theoretical FLOPs
    hidden_dim = 4096
    num_heads = 32
    head_dim = hidden_dim // num_heads
    num_layers = 32

    flops_info = {}
    for method_name, schedule_or_none in methods_to_profile.items():
        if method_name == "baseline":
            total_attn_flops = num_layers * 2 * NUM_VISUAL * NUM_VISUAL * hidden_dim  # approximate
            tokens_per_layer = {i: NUM_VISUAL for i in range(num_layers)}
        elif method_name == "taps_adaptive":
            # Approximate: use 50% compression starting at layer 18
            tokens_per_layer = {}
            for i in range(num_layers):
                if i < 18:
                    tokens_per_layer[i] = NUM_VISUAL
                elif i < 26:
                    tokens_per_layer[i] = int(NUM_VISUAL * 0.80)
                else:
                    tokens_per_layer[i] = int(NUM_VISUAL * 0.50)
        else:
            schedule = schedule_or_none if schedule_or_none else {}
            pruning_layers = sorted(schedule.keys())
            tokens_per_layer = {}
            current_tokens = NUM_VISUAL
            for i in range(num_layers):
                if i in schedule:
                    current_tokens = schedule[i]
                tokens_per_layer[i] = current_tokens

        total_seq_tokens = sum(tokens_per_layer.values())
        baseline_total = num_layers * NUM_VISUAL
        flops_reduction = 1.0 - total_seq_tokens / baseline_total if baseline_total > 0 else 0

        flops_info[method_name] = {
            "total_visual_token_layers": total_seq_tokens,
            "baseline_visual_token_layers": baseline_total,
            "flops_reduction_ratio": float(flops_reduction),
        }

    existing["flops_analysis"] = flops_info
    save_json(existing, output_path)

    return existing


# ============================================================================
# Experiment 5: Task-Type Analysis
# ============================================================================

def exp5_task_type_analysis(model, benchmark_data, output_dir):
    """Break down accuracy by task type / question category."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 5: Task-Type Analysis")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "task_type_analysis.json")
    existing = load_json(output_path)

    if existing and len(existing) >= 3:
        logger.info("  Task-type analysis already done, skipping.")
        return existing

    keep_ratio = 0.50

    # === POPE: yes/no breakdown ===
    if "pope_breakdown" not in existing:
        pope_samples = benchmark_data.get("pope", [])
        if pope_samples:
            logger.info("  Analyzing POPE yes/no breakdown...")
            categories = {"yes": [], "no": []}
            for s in pope_samples:
                gt = str(s["answer"]).strip().lower()
                if gt.startswith("yes"):
                    categories["yes"].append(s)
                else:
                    categories["no"].append(s)

            pope_results = {}
            methods = ["baseline", "taps_fixed", "taps_adaptive"]
            for method in methods:
                method_results = {}
                for cat_name, cat_samples in categories.items():
                    correct, total = 0, 0
                    for s in tqdm(cat_samples, desc=f"POPE-{cat_name}/{method}", leave=False):
                        if method == "baseline":
                            schedule = {}
                        elif method == "taps_adaptive":
                            schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
                        else:
                            schedule = taps_schedule(keep_ratio, NUM_VISUAL)
                        try:
                            result = generate_with_schedule(
                                model, s["image"], s["question"],
                                schedule=schedule, max_new_tokens=5, method_name=method,
                            )
                            if check_answer(result["answer"], s["answer"], "pope"):
                                correct += 1
                            total += 1
                        except:
                            total += 1
                    acc = correct / max(1, total) * 100
                    method_results[cat_name] = {"accuracy": acc, "total": total, "correct": correct}
                    logger.info(f"    POPE {cat_name} / {method}: {acc:.2f}% ({correct}/{total})")
                pope_results[method] = method_results

            existing["pope_breakdown"] = pope_results
            save_json(existing, output_path)

    # === TCP complexity distribution per benchmark ===
    if "tcp_distribution" not in existing:
        logger.info("  Analyzing TCP complexity distribution...")
        tcp_dist = {}
        for bench_name, samples in benchmark_data.items():
            complexities = [keyword_predict_complexity(s["question"]) for s in samples]
            token_budgets = []
            for c in complexities:
                sched = complexity_to_schedule(c, NUM_VISUAL, [18, 26])
                final_tokens = min(sched.values()) if sched else NUM_VISUAL
                token_budgets.append(final_tokens)

            tcp_dist[bench_name] = {
                "mean_complexity": float(np.mean(complexities)),
                "std_complexity": float(np.std(complexities)),
                "median_complexity": float(np.median(complexities)),
                "mean_tokens": float(np.mean(token_budgets)),
                "std_tokens": float(np.std(token_budgets)),
                "min_tokens": int(np.min(token_budgets)),
                "max_tokens": int(np.max(token_budgets)),
                "n_samples": len(samples),
                "complexity_histogram": {
                    f"{i/10:.1f}-{(i+1)/10:.1f}": int(np.sum((np.array(complexities) >= i/10) &
                                                                (np.array(complexities) < (i+1)/10)))
                    for i in range(10)
                },
            }
            logger.info(f"    {bench_name}: complexity={np.mean(complexities):.3f}±{np.std(complexities):.3f}, "
                        f"tokens={np.mean(token_budgets):.0f}±{np.std(token_budgets):.0f}")

        existing["tcp_distribution"] = tcp_dist
        save_json(existing, output_path)

    # === MMBench category breakdown (if available) ===
    if "mmbench_categories" not in existing and "mmbench" in benchmark_data:
        logger.info("  Analyzing MMBench category breakdown...")
        mmbench_samples = benchmark_data["mmbench"]

        # Classify questions by type based on keywords
        def classify_mmbench_question(q):
            q_lower = q.lower()
            if any(kw in q_lower for kw in ["count", "how many", "number"]):
                return "counting"
            elif any(kw in q_lower for kw in ["where", "position", "location", "left", "right", "above", "below"]):
                return "spatial"
            elif any(kw in q_lower for kw in ["color", "colour"]):
                return "attribute_color"
            elif any(kw in q_lower for kw in ["what is", "identify", "recognize"]):
                return "recognition"
            else:
                return "other"

        method_cat_results = {}
        for method in ["baseline", "taps_fixed"]:
            cat_correct = defaultdict(int)
            cat_total = defaultdict(int)

            for s in tqdm(mmbench_samples, desc=f"MMBench-cat/{method}", leave=False):
                cat = classify_mmbench_question(s["question"])
                if method == "baseline":
                    schedule = {}
                else:
                    schedule = taps_schedule(keep_ratio, NUM_VISUAL)
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=16, method_name=method,
                    )
                    if check_answer(result["answer"], s["answer"], "mmbench"):
                        cat_correct[cat] += 1
                    cat_total[cat] += 1
                except:
                    cat_total[cat] += 1

            method_cat_results[method] = {
                cat: {"accuracy": cat_correct[cat] / max(1, cat_total[cat]) * 100,
                      "correct": cat_correct[cat], "total": cat_total[cat]}
                for cat in cat_total
            }
            for cat in sorted(cat_total.keys()):
                acc = cat_correct[cat] / max(1, cat_total[cat]) * 100
                logger.info(f"    MMBench {cat} / {method}: {acc:.2f}% ({cat_correct[cat]}/{cat_total[cat]})")

        existing["mmbench_categories"] = method_cat_results
        save_json(existing, output_path)

    return existing


# ============================================================================
# Experiment 6: Cross-Model Scaling (13B)
# ============================================================================

def exp6_cross_model_13b(output_dir):
    """Run 13B model evaluation on all benchmarks."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 6: Cross-Model 13B Validation")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "cross_model_13b.json")
    existing = load_json(output_path)

    if not os.path.exists(MODEL_PATH_13B):
        logger.warning(f"  13B model not found at {MODEL_PATH_13B}. Skipping.")
        return existing

    benchmarks_13b = ["pope", "textvqa", "mmbench", "gqa"]
    keep_ratio = 0.50
    methods_13b = ["baseline", "fastv", "pyramiddrop", "taps_fixed", "taps_adaptive"]

    # Check if all are done
    all_done = all(
        f"{m}_{b}" in existing
        for m in methods_13b
        for b in benchmarks_13b
    )
    if all_done:
        logger.info("  13B evaluation already complete. Skipping.")
        return existing

    logger.info("  Loading 13B model...")
    model_13b = LLaVATAPSModel(MODEL_PATH_13B)

    logger.info("  Loading datasets...")
    benchmark_data_13b = {}
    for bench in benchmarks_13b:
        try:
            benchmark_data_13b[bench] = load_benchmark(bench, max_samples=2000)
        except Exception as e:
            logger.error(f"  Failed to load {bench}: {e}")

    for method_name in methods_13b:
        for bench_name, samples in benchmark_data_13b.items():
            key = f"{method_name}_{bench_name}"
            if key in existing:
                logger.info(f"  Skipping {key}")
                continue

            logger.info(f"  Running 13B {method_name} on {bench_name}...")
            correct, total, token_counts = 0, 0, []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"13B-{method_name}/{bench_name}", leave=False):
                if method_name == "baseline":
                    schedule = {}
                elif method_name == "taps_adaptive":
                    schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
                elif method_name in METHODS:
                    schedule = METHODS[method_name](keep_ratio, NUM_VISUAL)
                else:
                    continue
                try:
                    result = generate_with_schedule(
                        model_13b, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok, method_name=method_name,
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * keep_ratio)
            existing[key] = {
                "method": method_name, "benchmark": bench_name, "model": "13B",
                "accuracy": acc, "avg_tokens": avg_tok,
                "total": total, "correct": correct,
            }
            save_json(existing, output_path)
            logger.info(f"    {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

    del model_13b
    cleanup_gpu()
    return existing


# ============================================================================
# Experiment 7: Multi-Seed Robustness
# ============================================================================

def exp7_multi_seed(model, benchmark_data, output_dir):
    """Run 3 seeds with different sample orderings for variance estimation."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 7: Multi-Seed Robustness")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "multi_seed_results.json")
    existing = load_json(output_path)

    seeds = [42, 123, 456]
    keep_ratio = 0.50
    # Use POPE (fast) for multi-seed
    bench = "pope"
    samples = benchmark_data.get(bench, [])
    if not samples:
        logger.warning("  No POPE data for multi-seed. Skipping.")
        return existing

    max_samples_per_seed = min(2000, len(samples))

    methods = ["taps_fixed", "taps_adaptive", "pyramiddrop"]

    for method in methods:
        seed_accs = []
        for seed in seeds:
            key = f"{method}_seed{seed}"
            if key in existing:
                seed_accs.append(existing[key]["accuracy"])
                logger.info(f"  Skipping {key} (already done)")
                continue

            logger.info(f"  {method} seed={seed}...")
            rng = random.Random(seed)
            shuffled = list(range(len(samples)))
            rng.shuffle(shuffled)
            subset = shuffled[:max_samples_per_seed]

            correct, total = 0, 0
            for idx in tqdm(subset, desc=f"{method}/seed{seed}", leave=False):
                s = samples[idx]
                if method == "taps_adaptive":
                    schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
                elif method == "taps_fixed":
                    schedule = taps_schedule(keep_ratio, NUM_VISUAL)
                elif method == "pyramiddrop":
                    schedule = pyramiddrop_schedule(keep_ratio, NUM_VISUAL)
                else:
                    schedule = METHODS.get(method, lambda kr, nv: {})(keep_ratio, NUM_VISUAL)
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=5, method_name=method,
                    )
                    if check_answer(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                except:
                    total += 1

            acc = correct / max(1, total) * 100
            existing[key] = {"method": method, "seed": seed, "accuracy": acc,
                             "total": total, "correct": correct}
            save_json(existing, output_path)
            seed_accs.append(acc)
            logger.info(f"    {method} seed={seed}: {acc:.2f}%")

        if len(seed_accs) == len(seeds):
            mean_acc = np.mean(seed_accs)
            std_acc = np.std(seed_accs)
            existing[f"{method}_summary"] = {
                "mean": float(mean_acc), "std": float(std_acc),
                "seeds": seed_accs,
            }
            save_json(existing, output_path)
            logger.info(f"  {method}: {mean_acc:.2f}±{std_acc:.2f}%")

    return existing


# ============================================================================
# Experiment 8: TCP Adaptive Behavior Analysis
# ============================================================================

def exp8_tcp_behavior(benchmark_data, output_dir):
    """Analyze TCP predictions to demonstrate task-awareness."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 8: TCP Adaptive Behavior Analysis")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "tcp_behavior.json")
    existing = load_json(output_path)

    if existing and "per_benchmark" in existing:
        logger.info("  TCP behavior analysis already done. Skipping.")
        return existing

    results = {"per_benchmark": {}, "example_predictions": []}

    for bench_name, samples in benchmark_data.items():
        complexities = []
        token_budgets = []
        for s in samples:
            c = keyword_predict_complexity(s["question"])
            sched = complexity_to_schedule(c, NUM_VISUAL, [18, 26])
            final_tokens = min(sched.values()) if sched else NUM_VISUAL
            complexities.append(c)
            token_budgets.append(final_tokens)

        results["per_benchmark"][bench_name] = {
            "mean_complexity": float(np.mean(complexities)),
            "std_complexity": float(np.std(complexities)),
            "mean_tokens": float(np.mean(token_budgets)),
            "std_tokens": float(np.std(token_budgets)),
            "compression_ratio": 1.0 - float(np.mean(token_budgets)) / NUM_VISUAL,
            "min_complexity": float(np.min(complexities)),
            "max_complexity": float(np.max(complexities)),
            "percentiles": {
                "p10": float(np.percentile(complexities, 10)),
                "p25": float(np.percentile(complexities, 25)),
                "p50": float(np.percentile(complexities, 50)),
                "p75": float(np.percentile(complexities, 75)),
                "p90": float(np.percentile(complexities, 90)),
            },
        }

    # Save representative examples
    example_questions = [
        ("Is there a cat in the image?", "POPE-binary"),
        ("What color is the car?", "Simple-attribute"),
        ("How many people are sitting at the table?", "Counting"),
        ("What text is written on the sign?", "OCR"),
        ("What is the brand name on the bottle?", "Fine-grained OCR"),
        ("Describe the overall mood of this scene.", "Coarse-scene"),
        ("Where is the red ball relative to the blue box?", "Spatial"),
    ]
    for q, qtype in example_questions:
        c = keyword_predict_complexity(q)
        sched = complexity_to_schedule(c, NUM_VISUAL, [18, 26])
        final_tokens = min(sched.values()) if sched else NUM_VISUAL
        results["example_predictions"].append({
            "question": q, "type": qtype,
            "complexity": float(c), "final_tokens": final_tokens,
            "compression_ratio": 1.0 - final_tokens / NUM_VISUAL,
            "schedule": {str(k): v for k, v in sched.items()},
        })

    save_json(results, output_path)
    logger.info("  TCP behavior analysis complete.")
    return results


# ============================================================================
# Experiment 9: Qualitative Case Analysis
# ============================================================================

def exp9_qualitative_cases(model, benchmark_data, output_dir):
    """Collect success/failure examples for qualitative analysis."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 9: Qualitative Case Analysis")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "qualitative_cases.json")
    existing = load_json(output_path)

    if existing and len(existing.get("cases", [])) >= 20:
        logger.info("  Qualitative analysis already done. Skipping.")
        return existing

    keep_ratio = 0.50
    cases = []
    benchmarks_for_qual = ["pope", "textvqa"]

    for bench_name in benchmarks_for_qual:
        samples = benchmark_data.get(bench_name, [])[:500]
        if not samples:
            continue

        max_tok = max_tokens_for_benchmark(bench_name)

        for s in tqdm(samples, desc=f"qual/{bench_name}", leave=False):
            # Baseline
            try:
                base_answer = model.generate_baseline(s["image"], s["question"], max_new_tokens=max_tok)
                base_correct = check_answer(base_answer, s["answer"], bench_name)
            except:
                continue

            # TAPS adaptive
            try:
                schedule = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
                result = generate_with_schedule(
                    model, s["image"], s["question"],
                    schedule=schedule, max_new_tokens=max_tok, method_name="taps_adaptive",
                )
                taps_correct = check_answer(result["answer"], s["answer"], bench_name)
            except:
                continue

            complexity = keyword_predict_complexity(s["question"])

            # Interesting cases: baseline correct but TAPS wrong, or vice versa
            if base_correct != taps_correct:
                case_type = "taps_correct_base_wrong" if taps_correct else "base_correct_taps_wrong"
                cases.append({
                    "benchmark": bench_name,
                    "question": s["question"],
                    "ground_truth": str(s["answer"]) if not isinstance(s["answer"], list) else str(s["answer"][:3]),
                    "baseline_answer": base_answer,
                    "taps_answer": result["answer"],
                    "baseline_correct": base_correct,
                    "taps_correct": taps_correct,
                    "complexity": float(complexity),
                    "kept_tokens": result["kept_tokens"],
                    "case_type": case_type,
                })

            if len(cases) >= 50:
                break
        if len(cases) >= 50:
            break

    # Sort by case type
    cases.sort(key=lambda x: x["case_type"])
    results = {
        "cases": cases,
        "summary": {
            "taps_correct_base_wrong": sum(1 for c in cases if c["case_type"] == "taps_correct_base_wrong"),
            "base_correct_taps_wrong": sum(1 for c in cases if c["case_type"] == "base_correct_taps_wrong"),
            "total_cases": len(cases),
        }
    }
    save_json(results, output_path)
    logger.info(f"  Collected {len(cases)} qualitative cases.")
    return results


# ============================================================================
# Experiment 10: Comprehensive Compression Curves
# ============================================================================

def exp10_compression_curves(model, benchmark_data, output_dir):
    """Fine-grained compression ratio sweep."""
    logger.info("\n" + "=" * 70)
    logger.info("EXP 10: Comprehensive Compression Curves")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "compression_curves.json")
    existing = load_json(output_path)

    ratios = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    curve_benchmarks = ["pope", "textvqa"]
    methods = ["taps_fixed", "pyramiddrop"]

    for method_name in methods:
        for bench_name in curve_benchmarks:
            samples = benchmark_data.get(bench_name, [])
            if not samples:
                continue

            for kr in ratios:
                key = f"{method_name}@{kr:.2f}_{bench_name}"
                if key in existing:
                    logger.info(f"  Skipping {key}")
                    continue

                logger.info(f"  {method_name}@{kr:.0%} on {bench_name}...")
                correct, total, token_counts = 0, 0, []
                max_tok = max_tokens_for_benchmark(bench_name)

                if method_name == "taps_fixed":
                    schedule = taps_schedule(kr, NUM_VISUAL)
                else:
                    schedule = pyramiddrop_schedule(kr, NUM_VISUAL)

                for s in tqdm(samples, desc=f"{method_name}@{kr:.0%}/{bench_name}", leave=False):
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
                    except:
                        total += 1

                acc = correct / max(1, total) * 100
                avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * kr)
                existing[key] = {
                    "method": method_name, "keep_ratio": kr, "benchmark": bench_name,
                    "accuracy": acc, "avg_tokens": avg_tok,
                    "total": total, "correct": correct,
                }
                save_json(existing, output_path)
                logger.info(f"    {acc:.2f}% ({correct}/{total})")

    return existing


# ============================================================================
# Main Orchestrator
# ============================================================================

EXPERIMENTS = {
    1: ("Bootstrap Confidence Intervals", None),
    2: ("High Compression Ablation (25%)", None),
    3: ("Pareto Frontier Analysis", None),
    4: ("Efficiency Profiling", None),
    5: ("Task-Type Analysis", None),
    6: ("Cross-Model 13B", None),
    7: ("Multi-Seed Robustness", None),
    8: ("TCP Behavior Analysis", None),
    9: ("Qualitative Case Analysis", None),
    10: ("Compression Curves", None),
}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TAPS-VLM Complete Supplement Experiments")
    parser.add_argument("--phase", nargs="+", type=int, default=None,
                        help="Phase: 1=critical, 2=strengthen, 3=polish")
    parser.add_argument("--experiments", nargs="+", type=int, default=None)
    parser.add_argument("--skip", nargs="+", type=int, default=[])
    parser.add_argument("--max_samples", type=int, default=0, help="0=full dataset")
    parser.add_argument("--benchmarks", nargs="+", default=None)
    args = parser.parse_args()

    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info("TAPS-VLM: COMPLETE A-CONFERENCE SUPPLEMENT EXPERIMENTS")
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Output: {OUTPUT_BASE}")
    logger.info("=" * 70)

    # Determine experiments
    if args.experiments:
        experiments_to_run = args.experiments
    elif args.phase:
        experiments_to_run = []
        for phase in args.phase:
            if phase == 1:
                experiments_to_run.extend([1, 2, 3, 4])
            elif phase == 2:
                experiments_to_run.extend([5, 6, 7])
            elif phase == 3:
                experiments_to_run.extend([8, 9, 10])
    else:
        experiments_to_run = list(EXPERIMENTS.keys())

    experiments_to_run = [e for e in experiments_to_run if e not in args.skip]
    logger.info(f"Experiments to run: {experiments_to_run}")

    # Load model (7B) — shared across most experiments
    logger.info("\nLoading LLaVA-1.5-7B model...")
    model = LLaVATAPSModel(MODEL_PATH_7B)

    # Load datasets
    benchmarks = args.benchmarks or ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]
    logger.info(f"Loading datasets: {benchmarks}")
    benchmark_data = {}
    for bench in benchmarks:
        try:
            benchmark_data[bench] = load_benchmark(bench, args.max_samples)
        except Exception as e:
            logger.error(f"  Failed to load {bench}: {e}")
    logger.info(f"  Loaded {len(benchmark_data)} benchmarks")

    # Run experiments
    results_summary = {}

    for exp_num in experiments_to_run:
        exp_name = EXPERIMENTS.get(exp_num, (f"Unknown-{exp_num}", None))[0]
        exp_start = time.time()
        logger.info(f"\n{'#' * 70}")
        logger.info(f"# Experiment {exp_num}: {exp_name}")
        logger.info(f"{'#' * 70}")

        try:
            exp_dir = os.path.join(OUTPUT_BASE, f"exp{exp_num}")
            os.makedirs(exp_dir, exist_ok=True)

            if exp_num == 1:
                exp1_bootstrap_ci(model, benchmark_data, exp_dir)
            elif exp_num == 2:
                exp2_high_compression_ablation(model, benchmark_data, exp_dir)
            elif exp_num == 3:
                exp3_pareto_frontier(model, benchmark_data, exp_dir)
            elif exp_num == 4:
                exp4_efficiency_profiling(model, benchmark_data, exp_dir)
            elif exp_num == 5:
                exp5_task_type_analysis(model, benchmark_data, exp_dir)
            elif exp_num == 6:
                # 13B needs its own model loading
                exp6_cross_model_13b(exp_dir)
            elif exp_num == 7:
                exp7_multi_seed(model, benchmark_data, exp_dir)
            elif exp_num == 8:
                exp8_tcp_behavior(benchmark_data, exp_dir)
            elif exp_num == 9:
                exp9_qualitative_cases(model, benchmark_data, exp_dir)
            elif exp_num == 10:
                exp10_compression_curves(model, benchmark_data, exp_dir)

            elapsed = time.time() - exp_start
            results_summary[exp_num] = {"name": exp_name, "success": True, "hours": elapsed / 3600}
            logger.info(f"Experiment {exp_num} COMPLETED ({elapsed/3600:.2f}h)")

        except Exception as e:
            elapsed = time.time() - exp_start
            results_summary[exp_num] = {"name": exp_name, "success": False, "error": str(e), "hours": elapsed / 3600}
            logger.error(f"Experiment {exp_num} FAILED: {e}")
            import traceback; traceback.print_exc()

        cleanup_gpu()

    # Final summary
    end_time = datetime.now()
    duration = end_time - start_time
    total_h = duration.total_seconds() / 3600

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"{'#':<4} {'Experiment':<45} {'Status':<8} {'Time':>8}")
    print("-" * 70)
    for exp_num, info in sorted(results_summary.items()):
        status = "OK" if info["success"] else "FAIL"
        print(f"{exp_num:<4} {info['name']:<45} {status:<8} {info['hours']:.2f}h")
    succeeded = sum(1 for v in results_summary.values() if v["success"])
    total = len(results_summary)
    print(f"\nTotal: {succeeded}/{total} succeeded in {total_h:.2f}h")
    print(f"Results: {OUTPUT_BASE}/")

    # Save master summary
    save_json({
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_hours": total_h,
        "experiments": {str(k): v for k, v in results_summary.items()},
    }, os.path.join(OUTPUT_BASE, "master_summary.json"))


if __name__ == "__main__":
    main()
