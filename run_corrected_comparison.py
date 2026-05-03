#!/usr/bin/env python3
"""
Corrected baseline comparison with FIXED PyramidDrop schedule.

The original PyramidDrop schedule degenerates to single-shot at layer 24
when keep_ratio >= 0.50 (because l24*2 >= nv).

This version uses geometric progression for true pyramid behavior:
  Each stage reduces by kr^(1/3), distributing pruning across all layers.

Also adds a "late_single" method (single-shot at layer 24) to show that
the original "pyramiddrop" was effectively this.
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
# CORRECTED schedule generators
# ============================================================================

def fastv_schedule(kr, nv=576):
    """FastV: single-shot at layer 2."""
    return {2: max(1, int(nv * kr))}

def sparsevlm_schedule(kr, nv=576):
    """SparseVLM: geometric progressive at layers [2, 6, 15]."""
    final = max(1, int(nv * kr))
    per_stage = kr ** (1.0 / 3.0)
    l2 = max(final, int(nv * per_stage))
    l6 = max(final, int(l2 * per_stage))
    l15 = final
    return {2: l2, 6: l6, 15: l15}

def pyramiddrop_corrected_schedule(kr, nv=576):
    """CORRECTED PyramidDrop: geometric progression at layers [8, 16, 24].

    Each stage reduces token count by kr^(1/3), so after 3 stages
    the total reduction is kr.
    """
    final = max(1, int(nv * kr))
    per_stage = kr ** (1.0 / 3.0)
    l8 = max(final, int(nv * per_stage))
    l16 = max(final, int(l8 * per_stage))
    l24 = final
    return {8: l8, 16: l16, 24: l24}

def pyramiddrop_original_schedule(kr, nv=576):
    """Original (degenerate) PyramidDrop schedule for comparison."""
    final = max(1, int(nv * kr))
    l24 = final
    l16 = min(nv, max(l24, int(l24 * 2)))
    l8 = min(nv, max(l16, int(l16 * 2)))
    return {8: l8, 16: l16, 24: l24}

def late_single_schedule(kr, nv=576):
    """Single-shot at layer 24 (what degenerate PyramidDrop actually does)."""
    return {24: max(1, int(nv * kr))}

def taps_schedule(kr, nv=576):
    """TAPS-VLM: late progressive at layers [18, 26]."""
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {18: stage1, 26: final}

def taps_adaptive_schedule(prompt, nv=576):
    """TAPS-VLM adaptive."""
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[18, 26])

METHODS = {
    "baseline": lambda kr, nv: {},
    "fastv": fastv_schedule,
    "sparsevlm": sparsevlm_schedule,
    "pyramiddrop": pyramiddrop_corrected_schedule,
    "pyramiddrop_orig": pyramiddrop_original_schedule,
    "late_single_l24": late_single_schedule,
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
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench"])
    parser.add_argument("--keep_ratios", nargs="+", type=float, default=[0.50])
    parser.add_argument("--methods", nargs="+", default=None,
                       help="Specific methods to run. Default: all")
    parser.add_argument("--output_dir", default="experiments/corrected_comparison")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Print schedules for verification
    print("\nSchedule verification:")
    for kr in args.keep_ratios:
        print(f"\n  keep_ratio={kr:.0%} ({int(576*kr)} tokens):")
        for name, fn in METHODS.items():
            if name == "baseline":
                continue
            if name == "taps_adaptive":
                continue
            sched = fn(kr, 576)
            print(f"    {name:<22}: {sched}")
    print()

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in args.benchmarks:
        benchmark_data[bench] = load_benchmark(bench, args.max_samples)

    method_names = args.methods or ["baseline", "fastv", "sparsevlm", "pyramiddrop",
                                     "pyramiddrop_orig", "late_single_l24",
                                     "taps_fixed", "taps_adaptive"]

    results = {}
    for kr in args.keep_ratios:
        print(f"\n{'='*70}")
        print(f"COMPRESSION: keep_ratio={kr:.0%} ({int(576*kr)} tokens)")
        print(f"{'='*70}")

        for method_name in method_names:
            print(f"\n--- {method_name} ---")
            method_results = {}

            for bench in args.benchmarks:
                samples = benchmark_data[bench]
                correct = 0
                total = 0
                token_counts = []
                max_tok = max_tokens_for_benchmark(bench)

                for s in tqdm(samples, desc=f"  {bench}", leave=False):
                    if method_name == "baseline":
                        schedule = {}
                    elif method_name == "taps_adaptive":
                        schedule = taps_adaptive_schedule(s["question"], 576)
                    else:
                        schedule = METHODS[method_name](kr, 576)

                    try:
                        result = generate_with_schedule(
                            model, s["image"], s["question"],
                            schedule=schedule, max_new_tokens=max_tok,
                        )
                        if check_answer(result["answer"], s["answer"], bench):
                            correct += 1
                        total += 1
                        token_counts.append(result["kept_tokens"])
                    except Exception as e:
                        print(f"    Error: {e}")
                        total += 1

                acc = correct / max(1, total) * 100
                avg_tok = np.mean(token_counts) if token_counts else 576
                method_results[bench] = {"accuracy": acc, "avg_tokens": avg_tok,
                                         "total": total, "correct": correct}
                print(f"  {bench}: {acc:.1f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

            accs = [method_results[b]["accuracy"] for b in args.benchmarks if b in method_results]
            avg_acc = np.mean(accs) if accs else 0
            avg_tok = np.mean([method_results[b]["avg_tokens"] for b in args.benchmarks if b in method_results])

            key = f"{method_name}@{kr:.2f}"
            results[key] = {
                "method": method_name, "keep_ratio": kr,
                "avg_accuracy": avg_acc, "avg_tokens": avg_tok,
                "benchmarks": method_results,
            }
            print(f"  → Average: {avg_acc:.1f}%, {avg_tok:.0f} tokens")

            # Save intermediate
            with open(os.path.join(args.output_dir, "corrected_comparison.json"), "w") as f:
                json.dump(results, f, indent=2)

    # Print summary
    print("\n" + "=" * 100)
    print("CORRECTED COMPARISON SUMMARY")
    print("=" * 100)
    header = f"{'Method':<22} {'Tokens':>6}"
    for b in args.benchmarks:
        header += f" {b:>10}"
    header += f" {'Avg':>10}"
    print(header)
    print("-" * 100)

    for key in sorted(results.keys()):
        d = results[key]
        row = f"{d['method']:<22} {d['avg_tokens']:>6.0f}"
        for b in args.benchmarks:
            if b in d["benchmarks"]:
                row += f" {d['benchmarks'][b]['accuracy']:>9.1f}%"
            else:
                row += f" {'N/A':>10}"
        row += f" {d['avg_accuracy']:>9.1f}%"
        print(row)

    out_path = os.path.join(args.output_dir, "corrected_comparison.json")
    print(f"\nSaved to {out_path}")
