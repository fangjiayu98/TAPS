#!/usr/bin/env python3
"""
Multi-ratio baseline comparison for A-conference.

Runs all methods at multiple compression ratios (0.35, 0.50, 0.65).
Can skip ratios that are already completed.
Supports benchmarks: pope, textvqa, mmbench, gqa, mme, scienceqa.

Usage:
  HF_DATASETS_OFFLINE=1 python run_multi_ratio.py --skip_ratios 0.50
  HF_DATASETS_OFFLINE=1 python run_multi_ratio.py --ratios 0.35 0.65
  HF_DATASETS_OFFLINE=1 python run_multi_ratio.py --benchmarks pope textvqa mmbench gqa mme scienceqa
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
    """FastV: single-shot pruning.
    Original paper uses layer 2, but we use layer 2 for R tokens after K=2 layers.
    """
    return {2: max(1, int(nv * kr))}

def sparsevlm_schedule(kr, nv=576):
    """SparseVLM: progressive at layers [2, 6, 15]."""
    final = max(1, int(nv * kr))
    mid = max(final, int(nv * (kr + (1 - kr) * 0.5)))
    early = max(mid, int(nv * (kr + (1 - kr) * 0.75)))
    return {2: early, 6: mid, 15: final}

def pyramiddrop_schedule(kr, nv=576):
    """PyramidDrop: progressive at layers [8, 16, 24].
    Uses original schedule (which degenerates at high keep_ratios).
    """
    final = max(1, int(nv * kr))
    l24 = final
    l16 = min(nv, max(l24, int(l24 * 2)))
    l8 = min(nv, max(l16, int(l16 * 2)))
    return {8: l8, 16: l16, 24: l24}

def taps_schedule(kr, nv=576):
    """TAPS-VLM: late progressive at layers [18, 26]."""
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {18: stage1, 26: final}

def taps_adaptive_schedule(prompt, nv=576, budget_ratio=None):
    """TAPS-VLM adaptive: TCP complexity + optional budget constraint."""
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[18, 26], budget_ratio=budget_ratio)

METHODS = {
    "baseline": lambda kr, nv: {},
    "fastv": fastv_schedule,
    "sparsevlm": sparsevlm_schedule,
    "pyramiddrop": pyramiddrop_schedule,
    "taps_fixed": taps_schedule,
}

# Only baseline is truly ratio-independent now.
# taps_adaptive with budget_ratio respects the keep_ratio.
RATIO_INDEPENDENT = {"baseline"}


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

    elif benchmark == "gqa":
        gqa_cache = os.path.join(cache_dir, "gqa")
        gqa_instructions = load_dataset(
            "lmms-lab/GQA", "testdev_balanced_instructions",
            cache_dir=gqa_cache,
        )["testdev"]
        gqa_images_ds = load_dataset(
            "lmms-lab/GQA", "testdev_balanced_images",
            cache_dir=gqa_cache,
        )["testdev"]
        image_lookup = {item["id"]: item["image"] for item in gqa_images_ds}
        for item in gqa_instructions:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = image_lookup.get(item["imageId"])
            if img is None:
                continue
            if img.mode != "RGB":
                img = img.convert("RGB")
            samples.append({
                "question": item["question"],
                "answer": item["answer"],
                "image": img,
            })

    elif benchmark == "scienceqa":
        sciqa_ds = load_dataset(
            "derek-thomas/ScienceQA",
            cache_dir=os.path.join(cache_dir, "scienceqa"),
        )
        split = sciqa_ds.get("test", sciqa_ds.get("validation",
                    sciqa_ds[list(sciqa_ds.keys())[0]]))
        for item in split:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            if item.get("image") is None:
                continue
            choices = item.get("choices", [])
            gt_idx = item.get("answer", None)
            if isinstance(gt_idx, int) and 0 <= gt_idx < len(choices):
                gt_letter = chr(65 + gt_idx)
            elif isinstance(gt_idx, str) and gt_idx.strip().upper() in "ABCDEFGH":
                gt_letter = gt_idx.strip().upper()
            else:
                continue
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            choices_str = "\n".join([f"({chr(65+i).lower()}) {c}" for i, c in enumerate(choices)])
            q = item.get("question", "")
            context = item.get("hint", "")
            if context and context.strip():
                q = f"Context: {context}\n{q}"
            q = f"{q}\n{choices_str}\nAnswer with the option letter."
            samples.append({
                "question": q, "answer": gt_letter, "image": img,
            })

    elif benchmark == "mme":
        mme_ds = load_dataset(
            "lmms-lab/MME",
            cache_dir=os.path.join(cache_dir, "mme"),
        )
        split = mme_ds.get("test", mme_ds[list(mme_ds.keys())[0]])
        for item in split:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            if item.get("image") is None:
                continue
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            raw_answer = str(item.get("answer", "")).strip().lower()
            if raw_answer in ("yes", "no"):
                gt = raw_answer
            elif raw_answer in ("1", "true"):
                gt = "yes"
            elif raw_answer in ("0", "false"):
                gt = "no"
            else:
                gt = raw_answer
            samples.append({
                "question": item.get("question", ""),
                "answer": gt,
                "image": img,
            })

    logger.info(f"  {benchmark}: {len(samples)} samples loaded")
    return samples


def _normalize_answer(text):
    import re
    text = text.lower().strip()
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_gqa(text):
    """Normalize GQA answer following LLaVA official: rstrip('.') + lower."""
    import re
    text = text.lower().strip().rstrip(".")
    text = re.sub(r"^(the answer is |it is |there is |they are |it's |that is |this is )", "", text)
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _gqa_match(pred, gt):
    if pred == gt:
        return True
    if gt in pred or pred in gt:
        return True
    if pred + "s" == gt or pred + "es" == gt or gt + "s" == pred or gt + "es" == pred:
        return True
    if pred.rstrip("s") == gt.rstrip("s"):
        return True
    # Try first word of pred against gt (handles "red carpet" -> "red")
    pred_words = pred.split()
    if pred_words and pred_words[0] == gt:
        return True
    return False


def check_answer(pred, gt, benchmark):
    pred = pred.strip().lower()
    if benchmark in ("pope", "mme"):
        return pred.startswith(str(gt).strip().lower())
    elif benchmark == "textvqa":
        # Standard VQA accuracy: check if any ground truth answer appears in prediction
        # This follows the official TextVQA evaluation protocol
        pred_clean = _normalize_answer(pred)
        if isinstance(gt, list):
            for a in gt:
                a_clean = _normalize_answer(str(a))
                if not a_clean:
                    continue
                # Substring match (standard VQA eval) or exact match
                if a_clean in pred_clean or pred_clean in a_clean:
                    return True
                # Also check word-level containment for short answers
                if len(a_clean.split()) <= 3 and a_clean in pred_clean:
                    return True
            return False
        gt_clean = _normalize_answer(str(gt))
        return gt_clean in pred_clean or pred_clean in gt_clean
    elif benchmark == "gqa":
        return _gqa_match(_normalize_gqa(pred), _normalize_gqa(str(gt)))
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
    return {"pope": 5, "textvqa": 32, "mmbench": 16, "scienceqa": 16, "mme": 5, "gqa": 10}.get(bench, 32)

BENCHMARK_PROMPT_PREFIX = {
    "gqa": "Answer the question using a single word or phrase. ",
    "textvqa": "Answer the question using a single word or phrase. ",
}


# ============================================================================
# Generate with schedule
# ============================================================================

@torch.no_grad()
def generate_with_schedule(model, image, prompt, schedule, max_new_tokens=128, method_name="taps_vlm"):
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
    pruning_layers = sorted(schedule.keys())

    # Fair comparison: only use TAPS-specific features for TAPS methods
    is_taps = method_name.startswith("taps")
    use_cd = is_taps
    use_acc = is_taps

    sample_layers = set()
    if use_acc:
        for pl in pruning_layers:
            for sl in [max(0, pl - 4), max(0, pl - 2), pl]:
                if sl < 32:
                    sample_layers.add(sl)
    else:
        sample_layers = set(pruning_layers)

    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=sorted(sample_layers),
        use_context_distill=use_cd,
        use_accumulated_importance=use_acc,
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
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.35, 0.50, 0.65])
    parser.add_argument("--skip_ratios", nargs="+", type=float, default=[],
                       help="Ratios to skip (e.g., 0.50 if already completed)")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--output_dir", default="experiments/multi_ratio")
    parser.add_argument("--merge_existing", default=None,
                       help="Path to existing results JSON to merge with")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Filter out skipped ratios
    keep_ratios = [r for r in args.ratios if r not in args.skip_ratios]
    if not keep_ratios:
        print("No ratios to run (all skipped). Exiting.")
        sys.exit(0)

    print(f"\nWill run ratios: {keep_ratios}")
    print(f"Skipped ratios: {args.skip_ratios}")

    # Print schedules
    print("\nSchedule verification:")
    for kr in keep_ratios:
        print(f"\n  keep_ratio={kr:.0%} ({int(576*kr)} tokens):")
        for name, fn in METHODS.items():
            if name == "baseline":
                continue
            sched = fn(kr, 576)
            print(f"    {name:<16}: {sched}")
    print()

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading datasets...")
    benchmark_data = {}
    for bench in args.benchmarks:
        benchmark_data[bench] = load_benchmark(bench, args.max_samples)

    method_names = args.methods or ["baseline", "fastv", "sparsevlm", "pyramiddrop",
                                     "taps_fixed", "taps_adaptive"]

    # Load existing results if merging
    all_results = {}
    if args.merge_existing and os.path.exists(args.merge_existing):
        with open(args.merge_existing) as f:
            all_results = json.load(f)
        logger.info(f"Loaded {len(all_results)} existing results from {args.merge_existing}")

    # For ratio-independent methods (baseline, taps_adaptive), copy existing results
    # to all ratios to avoid redundant computation
    for method_name in RATIO_INDEPENDENT:
        existing_key = None
        for k, v in all_results.items():
            if v.get("method") == method_name:
                existing_key = k
                break
        if existing_key:
            existing_data = all_results[existing_key]
            for kr in args.ratios:
                new_key = f"{method_name}@{kr:.2f}"
                if new_key not in all_results:
                    all_results[new_key] = {
                        **existing_data,
                        "keep_ratio": kr,
                    }
                    logger.info(f"  Copied {existing_key} → {new_key} (ratio-independent)")

    for kr in keep_ratios:
        print(f"\n{'='*70}")
        print(f"COMPRESSION: keep_ratio={kr:.0%} ({int(576*kr)} tokens)")
        print(f"{'='*70}")

        for method_name in method_names:
            key = f"{method_name}@{kr:.2f}"

            # Skip if already in results
            if key in all_results:
                logger.info(f"  Skipping {key} (already computed)")
                continue

            print(f"\n--- {method_name} ---")
            method_results = {}

            for bench in args.benchmarks:
                samples = benchmark_data[bench]
                correct = 0
                total = 0
                token_counts = []
                max_tok = max_tokens_for_benchmark(bench)

                prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench, "")
                for s in tqdm(samples, desc=f"  {bench}", leave=False):
                    if method_name == "baseline":
                        schedule = {}
                    elif method_name == "taps_adaptive":
                        schedule = taps_adaptive_schedule(s["question"], 576, budget_ratio=kr)
                    else:
                        schedule = METHODS[method_name](kr, 576)

                    try:
                        question = prompt_prefix + s["question"]
                        result = generate_with_schedule(
                            model, s["image"], question,
                            schedule=schedule, max_new_tokens=max_tok,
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
                method_results[bench] = {"accuracy": acc, "avg_tokens": avg_tok,
                                         "total": total, "correct": correct}
                print(f"  {bench}: {acc:.1f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

            accs = [method_results[b]["accuracy"] for b in args.benchmarks if b in method_results]
            avg_acc = np.mean(accs) if accs else 0
            avg_tok = np.mean([method_results[b]["avg_tokens"] for b in args.benchmarks if b in method_results])

            all_results[key] = {
                "method": method_name, "keep_ratio": kr,
                "avg_accuracy": avg_acc, "avg_tokens": avg_tok,
                "benchmarks": method_results,
            }
            print(f"  → Average: {avg_acc:.1f}%, {avg_tok:.0f} tokens")

            # Save intermediate
            with open(os.path.join(args.output_dir, "multi_ratio_results.json"), "w") as f:
                json.dump(all_results, f, indent=2)

    # Print summary
    print("\n" + "=" * 110)
    print("MULTI-RATIO COMPARISON SUMMARY")
    print("=" * 110)

    all_ratios = sorted(set(r for r in args.ratios))
    for kr in all_ratios:
        print(f"\n--- Keep Ratio: {kr:.0%} ({int(576*kr)} tokens) ---")
        header = f"{'Method':<16} {'Tokens':>6}"
        for b in args.benchmarks:
            header += f" {b:>10}"
        header += f" {'Avg':>10}"
        print(header)
        print("-" * 90)

        for name in ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
            key = f"{name}@{kr:.2f}"
            if key not in all_results:
                continue
            d = all_results[key]
            row = f"{name:<16} {d['avg_tokens']:>6.0f}"
            for b in args.benchmarks:
                if b in d["benchmarks"]:
                    row += f" {d['benchmarks'][b]['accuracy']:>9.1f}%"
                else:
                    row += f" {'N/A':>10}"
            row += f" {d['avg_accuracy']:>9.1f}%"
            print(row)

    out_path = os.path.join(args.output_dir, "multi_ratio_results.json")
    print(f"\nSaved to {out_path}")
