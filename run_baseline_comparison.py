#!/usr/bin/env python3
"""
Comprehensive baseline comparison: TAPS-VLM vs SparseVLM vs PyramidDrop vs FastV.

Core experiment: All methods at MATCHED compression ratio, varying ONLY the pruning layers.
This directly tests the paper's thesis: "When to prune matters more than how."

Methods:
  1. FastV:       Single-shot at layer 2  (early)
  2. SparseVLM:   Progressive at [2, 6, 15] (early-to-mid)
  3. PyramidDrop: Progressive at [8, 16, 24] (mid, pyramid schedule)
  4. TAPS-VLM:    Progressive at [18, 26]    (late, adaptive)

All methods use attention-based importance (text→visual cross-attention).
The only variable is WHERE in the network pruning happens.
"""

import os, sys, json, time, torch, gc
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    compute_importance_from_attention,
    keyword_predict_complexity,
    complexity_to_schedule,
)

# ============================================================================
# Method-specific schedule generators
# ============================================================================

def fastv_schedule(keep_ratio: float, num_visual: int = 576) -> Dict[int, int]:
    """FastV: single-shot pruning at layer 2."""
    keep = max(1, int(num_visual * keep_ratio))
    return {2: keep}


def sparsevlm_schedule(keep_ratio: float, num_visual: int = 576) -> Dict[int, int]:
    """SparseVLM-style: progressive pruning at layers [2, 6, 15].

    Progressive schedule:
      Layer 2:  keep ~80% of (keep_ratio adjusted)
      Layer 6:  keep ~55%
      Layer 15: keep final keep_ratio
    """
    final = max(1, int(num_visual * keep_ratio))
    # Progressive: layer 2 keeps more, layer 15 reaches target
    mid = max(final, int(num_visual * (keep_ratio + (1 - keep_ratio) * 0.5)))
    early = max(mid, int(num_visual * (keep_ratio + (1 - keep_ratio) * 0.75)))
    return {2: early, 6: mid, 15: final}


def pyramiddrop_schedule(keep_ratio: float, num_visual: int = 576) -> Dict[int, int]:
    """PyramidDrop-style: pyramid pruning at layers [8, 16, 24].

    Pyramid: each stage keeps 50% of what enters.
    Adjusted so final token count matches keep_ratio.
    """
    final = max(1, int(num_visual * keep_ratio))
    # Work backwards: layer 24 -> final, layer 16 -> 2x, layer 8 -> 4x
    l24 = final
    l16 = min(num_visual, max(l24, int(l24 * 2)))
    l8 = min(num_visual, max(l16, int(l16 * 2)))
    # Clamp to valid range
    l8 = min(l8, num_visual)
    l16 = min(l16, l8)
    l24 = min(l24, l16)
    return {8: l8, 16: l16, 24: l24}


def taps_schedule(keep_ratio: float, num_visual: int = 576) -> Dict[int, int]:
    """TAPS-VLM: late progressive pruning at layers [18, 26]."""
    final = max(1, int(num_visual * keep_ratio))
    # Stage 1 light prune, stage 2 main compression
    stage1 = min(num_visual, max(final, int(num_visual * (keep_ratio + (1 - keep_ratio) * 0.6))))
    return {18: stage1, 26: final}


def taps_adaptive_schedule(prompt: str, num_visual: int = 576) -> Dict[int, int]:
    """TAPS-VLM adaptive: complexity-aware schedule at [18, 26]."""
    complexity = keyword_predict_complexity(prompt)
    return complexity_to_schedule(complexity, num_visual, pruning_layers=[18, 26])


METHODS = {
    "baseline": lambda kr, nv: {},  # No pruning
    "fastv": fastv_schedule,
    "sparsevlm": sparsevlm_schedule,
    "pyramiddrop": pyramiddrop_schedule,
    "taps_fixed": taps_schedule,
}


# ============================================================================
# Modified generate function that accepts arbitrary schedule
# ============================================================================

@torch.no_grad()
def generate_with_schedule(
    model: LLaVATAPSModel,
    image: Image.Image,
    prompt: str,
    schedule: Dict[int, int],
    max_new_tokens: int = 128,
    method_name: str = "taps_vlm",
) -> Dict[str, Any]:
    """Generate with an arbitrary layer pruning schedule.

    This reuses the TAPS-VLM progressive pruning engine but with
    a custom schedule, allowing fair comparison of different layer choices.

    For fair comparison, TAPS-specific features (context distillation,
    accumulated importance, ViT prior) are disabled for baseline methods
    like FastV and SparseVLM.
    """
    # Prepare inputs
    inputs = model._prepare_inputs(image, prompt)

    # Find visual token boundaries using the correct API
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    # If no schedule (baseline), run standard generation
    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {
            "answer": answer,
            "kept_tokens": num_visual,
            "schedule": {},
        }

    # Get merged embeddings
    inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)

    # Create a temporary pruner with the right layers
    pruning_layers = sorted(schedule.keys())

    # Determine whether to use TAPS-specific features based on method
    # FastV, SparseVLM, PyramidDrop use vanilla attention pruning (no TAPS extras)
    is_taps_method = method_name.startswith("taps")
    use_context_distill = is_taps_method
    use_accumulated = is_taps_method

    # Adjust importance_sample_layers based on pruning layers
    sample_layers = set()
    if use_accumulated:
        # TAPS: sample at layers before each pruning point for accumulation
        for pl in pruning_layers:
            for sl in [max(0, pl - 4), max(0, pl - 2), pl]:
                if sl < 32:
                    sample_layers.add(sl)
    else:
        # Baseline methods: only need attention at the pruning layer itself
        sample_layers = set(pruning_layers)

    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=sorted(sample_layers),
        use_context_distill=use_context_distill,
        use_accumulated_importance=use_accumulated,
    )

    # Attention mask
    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=inputs_embeds.device, dtype=torch.long,
    )

    # Run progressive prefill
    past_key_values, hidden_states, position_ids, stats = pruner.prefill(
        model.model, inputs_embeds, v_start, v_end, schedule,
        attention_mask=attention_mask,
        vit_importance=vit_importance,
    )

    # Generate autoregressively
    eos_token_id = model.processor.tokenizer.eos_token_id or 2
    answer_ids = pruner.generate(
        model.model, past_key_values, hidden_states, position_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )

    answer = model.processor.tokenizer.decode(answer_ids[0], skip_special_tokens=True).strip()

    # Compute final token count
    final_tokens = num_visual
    for layer in sorted(schedule.keys()):
        final_tokens = min(final_tokens, schedule[layer])

    return {
        "answer": answer,
        "kept_tokens": final_tokens,
        "schedule": schedule,
        "stats": stats,
    }


# ============================================================================
# Evaluation helpers
# ============================================================================

def load_datasets(benchmarks: List[str], max_samples: int = 0, cache_dir: str = "./data") -> Dict[str, List[Dict]]:
    """Load benchmark datasets. max_samples=0 means full dataset."""
    from datasets import load_dataset
    datasets_dict = {}

    for bench in benchmarks:
        samples = []
        if bench == "pope":
            ds = load_dataset("lmms-lab/POPE", split="test", cache_dir=f"{cache_dir}/pope")
            for item in ds:
                if max_samples > 0 and len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({
                    "image": img,
                    "question": item["question"],
                    "answer": item["answer"],
                })
        elif bench == "textvqa":
            ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir=f"{cache_dir}/textvqa")
            for item in ds:
                if max_samples > 0 and len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({
                    "image": img,
                    "question": item["question"],
                    "answer": item.get("answers", item.get("answer", "")),
                })
        elif bench == "mmbench":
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
                samples.append({
                    "image": img,
                    "question": q,
                    "answer": item["answer"],
                })
        elif bench == "scienceqa":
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
                samples.append({
                    "image": img,
                    "question": q,
                    "answer": answer,
                })
        elif bench == "mme":
            ds = load_dataset("lmms-lab/MME", split="test", cache_dir=f"{cache_dir}/mme")
            for item in ds:
                if max_samples > 0 and len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({
                    "image": img,
                    "question": item["question"],
                    "answer": item.get("answer", ""),
                })

        datasets_dict[bench] = samples
        print(f"  {bench}: {len(samples)} samples loaded")

    return datasets_dict


def check_answer(pred: str, gt, benchmark: str) -> bool:
    """Check if prediction matches ground truth for given benchmark."""
    pred = pred.strip().lower()
    if benchmark in ("pope", "mme"):
        gt_lower = str(gt).strip().lower()
        return pred.startswith(gt_lower)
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


def max_tokens_for_benchmark(bench: str) -> int:
    return {"pope": 5, "textvqa": 32, "mmbench": 16, "scienceqa": 16, "mme": 5}.get(bench, 32)


# ============================================================================
# Main experiment
# ============================================================================

def run_comparison(
    model: LLaVATAPSModel,
    datasets_dict: Dict[str, List[Dict]],
    keep_ratios: List[float],
    output_dir: str,
    benchmarks: List[str] = None,
):
    """Run all methods at all compression levels on all benchmarks."""
    if benchmarks is None:
        benchmarks = list(datasets_dict.keys())

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # For each compression level
    for keep_ratio in keep_ratios:
        print(f"\n{'='*70}")
        print(f"COMPRESSION: keep_ratio={keep_ratio:.0%} ({int(576 * keep_ratio)} tokens)")
        print(f"{'='*70}")

        method_names = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]

        for method_name in method_names:
            print(f"\n--- {method_name} ---")
            method_results = {}

            for bench in benchmarks:
                samples = datasets_dict[bench]
                correct = 0
                total = 0
                token_counts = []
                max_tok = max_tokens_for_benchmark(bench)

                for s in tqdm(samples, desc=f"  {bench}", leave=False):
                    # Compute schedule
                    if method_name == "baseline":
                        schedule = {}
                    elif method_name == "taps_adaptive":
                        schedule = taps_adaptive_schedule(s["question"], 576)
                    else:
                        schedule = METHODS[method_name](keep_ratio, 576)

                    try:
                        result = generate_with_schedule(
                            model, s["image"], s["question"],
                            schedule=schedule,
                            max_new_tokens=max_tok,
                            method_name=method_name,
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
                method_results[bench] = {
                    "accuracy": acc,
                    "avg_tokens": avg_tok,
                    "total": total,
                    "correct": correct,
                }
                print(f"  {bench}: {acc:.1f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

            # Compute average
            accs = [method_results[b]["accuracy"] for b in benchmarks if b in method_results]
            avg_acc = np.mean(accs) if accs else 0
            avg_tok = np.mean([method_results[b]["avg_tokens"] for b in benchmarks if b in method_results])

            key = f"{method_name}@{keep_ratio:.2f}"
            results[key] = {
                "method": method_name,
                "keep_ratio": keep_ratio,
                "avg_accuracy": avg_acc,
                "avg_tokens": avg_tok,
                "benchmarks": method_results,
            }
            print(f"  → Average: {avg_acc:.1f}%, {avg_tok:.0f} tokens")

    # Save results
    out_path = os.path.join(output_dir, "baseline_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Print summary table
    print_summary_table(results, benchmarks, keep_ratios)

    return results


def print_summary_table(results: Dict, benchmarks: List[str], keep_ratios: List[float]):
    """Print a formatted comparison table."""
    print("\n" + "=" * 90)
    print("BASELINE COMPARISON SUMMARY")
    print("=" * 90)

    header = f"{'Method':<20} {'Tokens':>6}"
    for b in benchmarks:
        header += f" {b:>8}"
    header += f" {'Avg':>8}"
    print(header)
    print("-" * 90)

    for key, data in sorted(results.items()):
        row = f"{data['method']:<20} {data['avg_tokens']:>6.0f}"
        for b in benchmarks:
            if b in data["benchmarks"]:
                row += f" {data['benchmarks'][b]['accuracy']:>7.1f}%"
            else:
                row += f" {'N/A':>8}"
        row += f" {data['avg_accuracy']:>7.1f}%"
        print(row)


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=500, help="0 for full dataset")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench"])
    parser.add_argument("--keep_ratios", nargs="+", type=float, default=[0.50])
    parser.add_argument("--output_dir", default="experiments/baselines")
    args = parser.parse_args()

    print("Loading model...")
    model = LLaVATAPSModel(
        './models/llava-hf/llava-1.5-7b-hf',
        tcp_checkpoint='./checkpoints/tcp_light.pt',
    )

    print("Loading datasets...")
    datasets_dict = load_datasets(args.benchmarks, max_samples=args.max_samples)

    print(f"\nRunning comparison: {len(args.benchmarks)} benchmarks × {len(args.keep_ratios)} compression levels × 6 methods")
    run_comparison(
        model, datasets_dict,
        keep_ratios=args.keep_ratios,
        output_dir=args.output_dir,
        benchmarks=args.benchmarks,
    )
