#!/usr/bin/env python3
"""
Comprehensive experiment suite for A-conference submission.

Runs all needed experiments in sequence:
  1. Multi-ratio baseline comparison (0.35, 0.50, 0.65)
  2. Component ablation on POPE + TextVQA
  3. Additional benchmarks (ScienceQA, MME)
  4. Efficiency analysis

Usage:
  HF_DATASETS_OFFLINE=1 python run_comprehensive.py --phase all
  HF_DATASETS_OFFLINE=1 python run_comprehensive.py --phase multi_ratio
  HF_DATASETS_OFFLINE=1 python run_comprehensive.py --phase additional_benchmarks
"""

import os, sys, json, time, torch, gc
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# Schedule generators
# ============================================================================

def fastv_schedule(kr, nv=576):
    return {2: max(1, int(nv * kr))}

def sparsevlm_schedule(kr, nv=576):
    final = max(1, int(nv * kr))
    mid = max(final, int(nv * (kr + (1 - kr) * 0.5)))
    early = max(mid, int(nv * (kr + (1 - kr) * 0.75)))
    return {2: early, 6: mid, 15: final}

def pyramiddrop_schedule(kr, nv=576):
    final = max(1, int(nv * kr))
    l24 = final
    l16 = min(nv, max(l24, int(l24 * 2)))
    l8 = min(nv, max(l16, int(l16 * 2)))
    return {8: l8, 16: l16, 24: l24}

def taps_schedule(kr, nv=576):
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {18: stage1, 26: final}

def taps_adaptive_schedule(prompt, nv=576):
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[18, 26])

METHODS = {
    "baseline": lambda kr, nv: {},
    "fastv": fastv_schedule,
    "sparsevlm": sparsevlm_schedule,
    "pyramiddrop": pyramiddrop_schedule,
    "taps_fixed": taps_schedule,
}


# ============================================================================
# Dataset loading
# ============================================================================

def load_benchmark(benchmark, max_samples=0, cache_dir="./data"):
    from datasets import load_dataset
    samples = []

    if benchmark == "pope":
        ds = load_dataset("lmms-lab/POPE", split="test", cache_dir=f"{cache_dir}/pope")
        for item in ds:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            samples.append({"image": img, "question": item["question"], "answer": item["answer"]})

    elif benchmark == "textvqa":
        ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir=f"{cache_dir}/textvqa")
        for item in ds:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            samples.append({"image": img, "question": item["question"],
                          "answer": item.get("answers", item.get("answer", ""))})

    elif benchmark == "mmbench":
        ds = load_dataset("lmms-lab/MMBench", name="en", split="dev", cache_dir=f"{cache_dir}/mmbench")
        for item in ds:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            q = item["question"]
            options = []
            for key in ["A", "B", "C", "D"]:
                if item.get(key):
                    options.append(f"({key.lower()}) {item[key]}")
            if options:
                q = f"{q}\n{chr(10).join(options)}\nAnswer with the option letter."
            samples.append({"image": img, "question": q, "answer": item["answer"]})

    elif benchmark == "scienceqa":
        ds = load_dataset("derek-thomas/ScienceQA", split="test", cache_dir=f"{cache_dir}/scienceqa")
        for item in ds:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            if item.get("image") is None:
                continue
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            q = item["question"]
            choices = item.get("choices", [])
            if choices:
                labels = "ABCDEFGH"
                opts = [f"({labels[i].lower()}) {c}" for i, c in enumerate(choices)]
                q = f"{q}\n{chr(10).join(opts)}\nAnswer with the option letter."
            answer_idx = item.get("answer", 0)
            answer = "ABCDEFGH"[answer_idx] if isinstance(answer_idx, int) else str(answer_idx)
            samples.append({"image": img, "question": q, "answer": answer})

    elif benchmark == "mme":
        ds = load_dataset("lmms-lab/MME", split="test", cache_dir=f"{cache_dir}/mme")
        for item in ds:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            samples.append({"image": img, "question": item["question"],
                          "answer": item.get("answer", "")})

    logger.info(f"  {benchmark}: {len(samples)} samples loaded")
    return samples


def check_answer(pred, gt, benchmark):
    pred = pred.strip().lower()
    if benchmark in ("pope", "mme"):
        return pred.startswith(str(gt).strip().lower())
    elif benchmark == "textvqa":
        if isinstance(gt, list):
            return any(str(a).lower() in pred for a in gt)
        return str(gt).lower() in pred
    elif benchmark in ("mmbench", "scienceqa"):
        gt_letter = str(gt).strip().upper()
        pred_upper = pred.strip().upper()
        if pred_upper and pred_upper[0] == gt_letter:
            return True
        if f"({gt_letter.lower()})" in pred.lower():
            return True
        return False
    return False


def max_tokens_for_benchmark(bench):
    return {"pope": 5, "textvqa": 32, "mmbench": 16, "scienceqa": 16, "mme": 5}.get(bench, 32)


# ============================================================================
# Generate with schedule
# ============================================================================

@torch.no_grad()
def generate_with_schedule(model, image, prompt, schedule, max_new_tokens=128):
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
    pruning_layers = sorted(schedule.keys())
    sample_layers = set()
    for pl in pruning_layers:
        for sl in [max(0, pl - 4), max(0, pl - 2), pl]:
            if sl < 32:
                sample_layers.add(sl)

    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=sorted(sample_layers),
    )

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=inputs_embeds.device, dtype=torch.long,
    )

    past_key_values, hidden_states, position_ids, stats = pruner.prefill(
        model.model, inputs_embeds, v_start, v_end, schedule,
        attention_mask=attention_mask, vit_importance=vit_importance,
    )

    eos_token_id = model.processor.tokenizer.eos_token_id or 2
    answer_ids = pruner.generate(
        model.model, past_key_values, hidden_states, position_ids,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
    )

    answer = model.processor.tokenizer.decode(answer_ids[0], skip_special_tokens=True).strip()
    final_tokens = num_visual
    for layer in sorted(schedule.keys()):
        final_tokens = min(final_tokens, schedule[layer])

    return {"answer": answer, "kept_tokens": final_tokens}


# ============================================================================
# Run single comparison
# ============================================================================

def run_comparison(model, benchmark_data, benchmarks, keep_ratio, method_names=None):
    """Run all methods at a single keep_ratio on given benchmarks."""
    if method_names is None:
        method_names = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]

    results = {}
    for method_name in method_names:
        logger.info(f"  Method: {method_name}")
        method_results = {}

        for bench in benchmarks:
            samples = benchmark_data[bench]
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench)

            for s in tqdm(samples, desc=f"    {bench}", leave=False):
                if method_name == "baseline":
                    schedule = {}
                elif method_name == "taps_adaptive":
                    schedule = taps_adaptive_schedule(s["question"], 576)
                else:
                    schedule = METHODS[method_name](keep_ratio, 576)

                try:
                    result = generate_with_schedule(model, s["image"], s["question"],
                                                   schedule=schedule, max_new_tokens=max_tok)
                    if check_answer(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else 576
            method_results[bench] = {"accuracy": acc, "avg_tokens": avg_tok,
                                     "total": total, "correct": correct}
            logger.info(f"    {bench}: {acc:.1f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

        accs = [method_results[b]["accuracy"] for b in benchmarks if b in method_results]
        avg_acc = np.mean(accs) if accs else 0
        avg_tok = np.mean([method_results[b]["avg_tokens"] for b in benchmarks if b in method_results])
        results[method_name] = {
            "avg_accuracy": avg_acc, "avg_tokens": avg_tok,
            "benchmarks": method_results,
        }
        logger.info(f"    → Average: {avg_acc:.1f}%, {avg_tok:.0f} tokens")

    return results


# ============================================================================
# Phase runners
# ============================================================================

def phase_multi_ratio(model, output_dir):
    """Phase 1: Multi-ratio comparison on main benchmarks."""
    logger.info("\n" + "=" * 70)
    logger.info("PHASE: Multi-ratio Baseline Comparison")
    logger.info("=" * 70)

    benchmarks = ["pope", "textvqa", "mmbench"]
    keep_ratios = [0.35, 0.50, 0.65]

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in benchmarks:
        benchmark_data[bench] = load_benchmark(bench)

    all_results = {}
    for kr in keep_ratios:
        logger.info(f"\n--- Keep Ratio: {kr:.0%} ({int(576*kr)} tokens) ---")
        results = run_comparison(model, benchmark_data, benchmarks, kr)
        for name, data in results.items():
            key = f"{name}@{kr:.2f}"
            all_results[key] = {"method": name, "keep_ratio": kr, **data}

    out_path = os.path.join(output_dir, "multi_ratio_comparison.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    # Print summary
    print("\n" + "=" * 100)
    print("MULTI-RATIO COMPARISON SUMMARY")
    print("=" * 100)
    for kr in keep_ratios:
        print(f"\n--- Keep Ratio: {kr:.0%} ({int(576*kr)} tokens) ---")
        header = f"{'Method':<16} {'Tokens':>6}"
        for b in benchmarks:
            header += f" {b:>10}"
        header += f" {'Avg':>10}"
        print(header)
        print("-" * 80)
        for name in ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
            key = f"{name}@{kr:.2f}"
            if key not in all_results:
                continue
            d = all_results[key]
            row = f"{name:<16} {d['avg_tokens']:>6.0f}"
            for b in benchmarks:
                if b in d["benchmarks"]:
                    row += f" {d['benchmarks'][b]['accuracy']:>9.1f}%"
                else:
                    row += f" {'N/A':>10}"
            row += f" {d['avg_accuracy']:>9.1f}%"
            print(row)

    return all_results


def phase_additional_benchmarks(model, output_dir):
    """Phase 2: Run on additional benchmarks (ScienceQA, MME) for key methods."""
    logger.info("\n" + "=" * 70)
    logger.info("PHASE: Additional Benchmarks (ScienceQA, MME)")
    logger.info("=" * 70)

    benchmarks = ["scienceqa", "mme"]
    keep_ratio = 0.50

    # Only run key methods to save time
    method_names = ["baseline", "pyramiddrop", "taps_fixed", "taps_adaptive"]

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in benchmarks:
        benchmark_data[bench] = load_benchmark(bench)

    results = run_comparison(model, benchmark_data, benchmarks, keep_ratio, method_names)

    out_path = os.path.join(output_dir, "additional_benchmarks.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    return results


def phase_efficiency(model, output_dir):
    """Phase 3: Efficiency analysis."""
    logger.info("\n" + "=" * 70)
    logger.info("PHASE: Efficiency Analysis")
    logger.info("=" * 70)

    # Import and run the efficiency script
    from run_efficiency_analysis import run_efficiency_analysis, load_pope_samples
    samples = load_pope_samples(200)
    results = run_efficiency_analysis(model, samples, keep_ratio=0.50, output_dir=output_dir)
    return results


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Comprehensive experiments for A-conference")
    parser.add_argument("--phase", default="all",
                       choices=["all", "multi_ratio", "additional_benchmarks", "efficiency"])
    parser.add_argument("--output_dir", default="experiments/comprehensive")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    if args.phase in ("all", "multi_ratio"):
        phase_multi_ratio(model, args.output_dir)

    if args.phase in ("all", "additional_benchmarks"):
        phase_additional_benchmarks(model, args.output_dir)

    if args.phase in ("all", "efficiency"):
        phase_efficiency(model, args.output_dir)

    logger.info("\nAll phases complete!")
