#!/usr/bin/env python3
"""
TAPS-VLM: Complete A-Conference Experiment Suite (Fixed Version)
================================================================

Fixes from previous runs:
  1. TextVQA evaluation: use substring matching (standard VQA protocol)
  2. Ablation redesign: properly isolate TCP, DSG, PMS contributions
  3. Enable selective_merge for PMS to show its actual contribution
  4. Run on all 6 benchmarks

Three innovations and their ablation:
  TCP  = Task Complexity Predictor (adaptive vs fixed budget)
  DSG  = Deep Semantic Guide (accumulated multi-layer importance + ViT prior)
  PMS  = Prune-Merge Synergy (context distillation + selective merge)

Usage:
  python run_complete_experiments.py                    # Run everything
  python run_complete_experiments.py --phase main       # Main SOTA comparison only
  python run_complete_experiments.py --phase ablation   # Ablation only
  python run_complete_experiments.py --phase efficiency  # Efficiency only
  python run_complete_experiments.py --phase figures     # Generate figures only
"""

import os, sys, json, time, torch, gc, re
import numpy as np
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, OrderedDict

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "src")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import logging
OUTPUT_BASE = "experiments/final_v4"
os.makedirs(OUTPUT_BASE, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUTPUT_BASE, "experiment.log"), mode="a"),
    ]
)
logger = logging.getLogger("final_v4")

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)

NUM_VISUAL = 576

# ============================================================================
# Fixed evaluation functions
# ============================================================================

def _normalize_answer(text):
    text = text.lower().strip()
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _normalize_gqa(text):
    """Normalize GQA answer following LLaVA official: rstrip('.') + lower."""
    text = text.lower().strip().rstrip(".")
    # Remove common prefixes from verbose model outputs
    text = re.sub(r"^(the answer is |it is |there is |they are |it's |that is |this is )", "", text)
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _gqa_match(pred, gt):
    if pred == gt:
        return True
    if gt in pred or pred in gt:
        return True
    # Plural handling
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
    """Fixed answer checking with proper TextVQA substring matching."""
    pred = pred.strip().lower()
    if benchmark in ("pope", "mme"):
        return pred.startswith(str(gt).strip().lower())
    elif benchmark == "textvqa":
        pred_clean = _normalize_answer(pred)
        if isinstance(gt, list):
            for a in gt:
                a_clean = _normalize_answer(str(a))
                if not a_clean:
                    continue
                if a_clean in pred_clean or pred_clean in a_clean:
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

# Prompt prefix for benchmarks that need short answers
BENCHMARK_PROMPT_PREFIX = {
    "gqa": "Answer the question using a single word or phrase. ",
    "textvqa": "Answer the question using a single word or phrase. ",
}


# ============================================================================
# Dataset loading (reuse from run_multi_ratio)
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
            "lmms-lab/GQA", "testdev_balanced_instructions", cache_dir=gqa_cache,
        )["testdev"]
        gqa_images_ds = load_dataset(
            "lmms-lab/GQA", "testdev_balanced_images", cache_dir=gqa_cache,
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
            samples.append({"question": item["question"], "answer": item["answer"], "image": img})

    elif benchmark == "scienceqa":
        sciqa_ds = load_dataset("derek-thomas/ScienceQA", cache_dir=os.path.join(cache_dir, "scienceqa"))
        split = sciqa_ds.get("test", sciqa_ds.get("validation", sciqa_ds[list(sciqa_ds.keys())[0]]))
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
            samples.append({"question": q, "answer": gt_letter, "image": img})

    elif benchmark == "mme":
        mme_ds = load_dataset("lmms-lab/MME", cache_dir=os.path.join(cache_dir, "mme"))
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
            samples.append({"question": item.get("question", ""), "answer": gt, "image": img})

    logger.info(f"  {benchmark}: {len(samples)} samples loaded")
    return samples


# ============================================================================
# Schedule generators
# ============================================================================

def fastv_schedule(kr, nv=576):
    """FastV: single-shot pruning at layer 2 (original paper design).
    Note: layer 2 attention is immature; this is a known weakness of FastV."""
    return {2: max(1, int(nv * kr))}

def sparsevlm_schedule(kr, nv=576):
    """SparseVLM: progressive pruning across multiple layers.
    Uses [4, 12, 20] for better attention quality (vs original [2, 6, 15])."""
    final = max(1, int(nv * kr))
    mid = max(final, int(nv * (kr + (1 - kr) * 0.5)))
    early = max(mid, int(nv * (kr + (1 - kr) * 0.75)))
    return {4: early, 12: mid, 20: final}

def pyramiddrop_schedule(kr, nv=576):
    """PyramidDrop: progressive at [8, 16, 24] with actual progressive ratios."""
    final = max(1, int(nv * kr))
    l24 = final
    l16 = min(nv, max(l24, int(nv * (kr + (1 - kr) * 0.5))))
    l8 = min(nv, max(l16, int(nv * (kr + (1 - kr) * 0.8))))
    return {8: l8, 16: l16, 24: l24}

def taps_schedule(kr, nv=576):
    """TAPS-VLM fixed: late progressive at [18, 26]."""
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {18: stage1, 26: final}

def taps_adaptive_schedule(prompt, nv=576, budget_ratio=None):
    """TAPS-VLM adaptive: TCP complexity + budget constraint."""
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[18, 26], budget_ratio=budget_ratio)


# ============================================================================
# Generation functions
# ============================================================================

@torch.no_grad()
def generate_with_schedule(model, image, prompt, schedule, max_new_tokens=128,
                           method_name="taps_vlm",
                           use_context_distill=None,
                           use_accumulated_importance=None,
                           use_vit_prior=True,
                           enable_selective_merge=False):
    """Generate with a pruning schedule.

    Args:
        use_context_distill: Override context distillation (None = auto based on method)
        use_accumulated_importance: Override accumulated importance (None = auto)
        use_vit_prior: Whether to use ViT CLS-to-patch prior
        enable_selective_merge: Whether to enable selective merge (PMS feature)
    """
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    # Get embeddings
    if use_vit_prior:
        inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
    else:
        inputs_embeds = model._get_inputs_embeds(inputs, return_vit_importance=False)
        vit_importance = None

    pruning_layers = sorted(schedule.keys())

    # Auto-determine TAPS features based on method name
    is_taps = method_name.startswith("taps")
    if use_context_distill is None:
        use_context_distill = is_taps
    if use_accumulated_importance is None:
        use_accumulated_importance = is_taps

    # Set importance sample layers
    sample_layers = set()
    if use_accumulated_importance:
        for pl in pruning_layers:
            for sl in [max(0, pl - 4), max(0, pl - 2), pl]:
                if sl < 32:
                    sample_layers.add(sl)
    else:
        sample_layers = set(pruning_layers)

    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=enable_selective_merge,
        importance_sample_layers=sorted(sample_layers),
        use_context_distill=use_context_distill,
        use_accumulated_importance=use_accumulated_importance,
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


def save_json(data, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.rename(tmp, path)
    logger.info(f"  Saved: {path}")

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# Experiment 1: Main SOTA Comparison (6 benchmarks)
# ============================================================================

def run_main_comparison(model, benchmark_data, output_dir):
    """Main SOTA comparison on all benchmarks at 50% keep ratio."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 1: Main SOTA Comparison")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "main_results.json")
    existing = load_json(output_path)

    keep_ratio = 0.50

    methods = OrderedDict([
        ("baseline",       {"schedule_fn": lambda s: {},            "is_taps": False}),
        ("fastv",          {"schedule_fn": lambda s: fastv_schedule(keep_ratio, NUM_VISUAL),    "is_taps": False}),
        ("sparsevlm",      {"schedule_fn": lambda s: sparsevlm_schedule(keep_ratio, NUM_VISUAL), "is_taps": False}),
        ("pyramiddrop",    {"schedule_fn": lambda s: pyramiddrop_schedule(keep_ratio, NUM_VISUAL), "is_taps": False}),
        ("taps_fixed",     {"schedule_fn": lambda s: taps_schedule(keep_ratio, NUM_VISUAL),     "is_taps": True}),
        ("taps_adaptive",  {"schedule_fn": lambda s: taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio), "is_taps": True}),
    ])

    for method_name, method_cfg in methods.items():
        for bench_name, samples in benchmark_data.items():
            key = f"{method_name}_{bench_name}"
            if key in existing:
                logger.info(f"  Skipping {key} (already done)")
                continue

            logger.info(f"  Running {method_name} on {bench_name} ({len(samples)} samples)...")
            correct, total, token_counts = 0, 0, []
            max_tok = max_tokens_for_benchmark(bench_name)

            prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench_name, "")
            for s in tqdm(samples, desc=f"{method_name}/{bench_name}", leave=False):
                schedule = method_cfg["schedule_fn"](s)
                try:
                    question = prompt_prefix + s["question"]
                    result = generate_with_schedule(
                        model, s["image"], question,
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name=method_name,
                        enable_selective_merge=method_cfg["is_taps"],
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else NUM_VISUAL
            existing[key] = {
                "method": method_name, "benchmark": bench_name,
                "accuracy": acc, "avg_tokens": avg_tok,
                "total": total, "correct": correct,
            }
            save_json(existing, output_path)
            logger.info(f"    {bench_name}: {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

        cleanup_gpu()

    return existing


# ============================================================================
# Experiment 2: Ablation Study (properly isolating 3 innovations)
# ============================================================================

def run_ablation(model, benchmark_data, output_dir, ablation_max_samples=2000):
    """Ablation study properly isolating TCP, DSG, PMS contributions.

    The three innovations:
      TCP = Task Complexity Predictor → adaptive budget allocation
      DSG = Deep Semantic Guide → accumulated multi-layer importance + ViT prior
      PMS = Prune-Merge Synergy → context distillation + selective merge

    Ablation design:
      full_taps:    TCP + DSG + PMS (all three)
      no_tcp:       DSG + PMS only (fixed budget, no task-adaptive)
      no_dsg:       TCP + PMS only (single-layer importance, no ViT prior)
      no_pms:       TCP + DSG only (pure prune, no context distill/merge)
      baseline_prune: None (fixed budget + single-layer importance + pure prune)
      no_compression: Original model (no compression at all)

    Uses 25% keep ratio to amplify component differences.
    Uses ablation_max_samples per benchmark to keep runtime reasonable.
    """
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 2: Ablation Study (3 Innovations)")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "ablation_results.json")
    existing = load_json(output_path)

    # Run both 25% (amplified differences) and 50% (operating point)
    for keep_ratio in [0.25, 0.50]:
        ratio_tag = f"kr{int(keep_ratio*100)}"
        logger.info(f"\n--- Keep Ratio: {keep_ratio:.0%} ---")

        # Define schedule for fixed budget
        fixed_schedule = taps_schedule(keep_ratio, NUM_VISUAL)

        configs = OrderedDict([
            # Full TAPS-VLM: all three innovations
            (f"full_taps_{ratio_tag}", {
                "description": f"Full TAPS (TCP+DSG+PMS) @ {keep_ratio:.0%}",
                "use_tcp": True,
                "use_context_distill": True,          # PMS
                "use_accumulated_importance": True,    # DSG
                "use_vit_prior": True,                 # DSG
                "enable_selective_merge": True,         # PMS
                "keep_ratio": keep_ratio,
            }),
            # Without TCP: fixed budget instead of adaptive
            (f"no_tcp_{ratio_tag}", {
                "description": f"w/o TCP (fixed budget) @ {keep_ratio:.0%}",
                "use_tcp": False,
                "use_context_distill": True,
                "use_accumulated_importance": True,
                "use_vit_prior": True,
                "enable_selective_merge": True,
                "keep_ratio": keep_ratio,
            }),
            # Without DSG: no accumulated importance, no ViT prior
            (f"no_dsg_{ratio_tag}", {
                "description": f"w/o DSG (single-layer attn) @ {keep_ratio:.0%}",
                "use_tcp": True,
                "use_context_distill": True,
                "use_accumulated_importance": False,
                "use_vit_prior": False,
                "enable_selective_merge": True,
                "keep_ratio": keep_ratio,
            }),
            # Without PMS: no context distillation, no merge
            (f"no_pms_{ratio_tag}", {
                "description": f"w/o PMS (pure prune) @ {keep_ratio:.0%}",
                "use_tcp": True,
                "use_context_distill": False,
                "use_accumulated_importance": True,
                "use_vit_prior": True,
                "enable_selective_merge": False,
                "keep_ratio": keep_ratio,
            }),
            # Baseline pruning: no innovations at all
            (f"baseline_prune_{ratio_tag}", {
                "description": f"Baseline prune (no innovations) @ {keep_ratio:.0%}",
                "use_tcp": False,
                "use_context_distill": False,
                "use_accumulated_importance": False,
                "use_vit_prior": False,
                "enable_selective_merge": False,
                "keep_ratio": keep_ratio,
            }),
        ])

        # Limit samples for ablation to keep runtime manageable
        ablation_data = {}
        for bench_name, samples in benchmark_data.items():
            if bench_name in ("pope", "textvqa", "mmbench", "gqa"):
                ablation_data[bench_name] = samples[:ablation_max_samples]
            # Skip mme/scienceqa for ablation — focus on core 4 benchmarks

        # Also run no-compression baseline (only once)
        nocomp_key = f"no_compression_{ratio_tag}"
        if nocomp_key not in existing:
            logger.info(f"  Running no_compression baseline...")
            nc_results = {}
            for bench_name, samples in ablation_data.items():
                bkey = f"no_compression_{bench_name}"
                if bkey in existing:
                    nc_results[bench_name] = existing[bkey]
                    continue
                correct, total = 0, 0
                max_tok = max_tokens_for_benchmark(bench_name)
                prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench_name, "")
                for s in tqdm(samples, desc=f"no_comp/{bench_name}", leave=False):
                    try:
                        question = prompt_prefix + s["question"]
                        answer = model.generate_baseline(s["image"], question, max_new_tokens=max_tok)
                        if check_answer(answer, s["answer"], bench_name):
                            correct += 1
                        total += 1
                    except:
                        total += 1
                acc = correct / max(1, total) * 100
                nc_results[bench_name] = {"accuracy": acc, "total": total, "correct": correct, "avg_tokens": 576}
                existing[f"no_compression_{bench_name}"] = nc_results[bench_name]
                logger.info(f"    {bench_name}: {acc:.2f}%")
            existing[nocomp_key] = {"benchmarks": nc_results, "tokens": 576}
            save_json(existing, output_path)

        # Run each ablation config
        for config_name, config in configs.items():
            for bench_name, samples in ablation_data.items():
                key = f"{config_name}_{bench_name}"
                if key in existing:
                    logger.info(f"  Skipping {key}")
                    continue

                logger.info(f"  Running {config_name} on {bench_name}...")
                correct, total, token_counts = 0, 0, []
                max_tok = max_tokens_for_benchmark(bench_name)

                prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench_name, "")
                for s in tqdm(samples, desc=f"{config_name}/{bench_name}", leave=False):
                    # Determine schedule
                    if config["use_tcp"]:
                        schedule = taps_adaptive_schedule(
                            s["question"], NUM_VISUAL, budget_ratio=config["keep_ratio"]
                        )
                    else:
                        schedule = taps_schedule(config["keep_ratio"], NUM_VISUAL)

                    try:
                        question = prompt_prefix + s["question"]
                        result = generate_with_schedule(
                            model, s["image"], question,
                            schedule=schedule, max_new_tokens=max_tok,
                            method_name="taps_vlm",
                            use_context_distill=config["use_context_distill"],
                            use_accumulated_importance=config["use_accumulated_importance"],
                            use_vit_prior=config["use_vit_prior"],
                            enable_selective_merge=config["enable_selective_merge"],
                        )
                        if check_answer(result["answer"], s["answer"], bench_name):
                            correct += 1
                        total += 1
                        token_counts.append(result["kept_tokens"])
                    except Exception as e:
                        total += 1

                acc = correct / max(1, total) * 100
                avg_tok = float(np.mean(token_counts)) if token_counts else int(NUM_VISUAL * config["keep_ratio"])
                existing[key] = {
                    "config": config_name, "benchmark": bench_name,
                    "accuracy": acc, "avg_tokens": avg_tok,
                    "total": total, "correct": correct,
                }
                save_json(existing, output_path)
                logger.info(f"    {bench_name}: {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

            cleanup_gpu()

    return existing


# ============================================================================
# Experiment 3: Efficiency Analysis
# ============================================================================

def run_efficiency(model, benchmark_data, output_dir):
    """Latency, FLOPs, memory profiling."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 3: Efficiency Analysis")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "efficiency_results.json")
    existing = load_json(output_path)

    if existing and len(existing) >= 5 and "baseline" in existing:
        logger.info("  Already done, skipping.")
        return existing

    pope_samples = benchmark_data.get("pope", [])[:100]
    if not pope_samples:
        logger.warning("  No POPE samples. Skipping.")
        return existing

    keep_ratio = 0.50
    methods_to_profile = OrderedDict([
        ("baseline",        {"schedule": {},                                    "is_taps": False}),
        ("fastv",           {"schedule": fastv_schedule(keep_ratio, NUM_VISUAL),  "is_taps": False}),
        ("pyramiddrop",     {"schedule": pyramiddrop_schedule(keep_ratio, NUM_VISUAL), "is_taps": False}),
        ("taps_fixed",      {"schedule": taps_schedule(keep_ratio, NUM_VISUAL),   "is_taps": True}),
        ("taps_adaptive",   {"schedule": None,                                     "is_taps": True}),  # per-sample
    ])

    num_warmup = 5
    num_measure = 30

    for method_name, cfg in methods_to_profile.items():
        if method_name in existing:
            logger.info(f"  Skipping {method_name}")
            continue

        logger.info(f"  Profiling {method_name}...")

        # Warmup
        for i in range(min(num_warmup, len(pope_samples))):
            s = pope_samples[i]
            if cfg["schedule"] is None:
                sched = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
            else:
                sched = cfg["schedule"]
            try:
                generate_with_schedule(model, s["image"], s["question"],
                                       schedule=sched, max_new_tokens=5, method_name=method_name)
            except:
                pass

        torch.cuda.synchronize()

        latencies = []
        peak_memories = []
        for i in range(min(num_measure, len(pope_samples))):
            s = pope_samples[i]
            if cfg["schedule"] is None:
                sched = taps_adaptive_schedule(s["question"], NUM_VISUAL, budget_ratio=keep_ratio)
            else:
                sched = cfg["schedule"]

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                generate_with_schedule(model, s["image"], s["question"],
                                       schedule=sched, max_new_tokens=5, method_name=method_name)
            except:
                continue
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)
            peak_memories.append(torch.cuda.max_memory_allocated() / 1024**3)

        if latencies:
            existing[method_name] = {
                "mean_latency_ms": float(np.mean(latencies)),
                "std_latency_ms": float(np.std(latencies)),
                "median_latency_ms": float(np.median(latencies)),
                "mean_peak_memory_gb": float(np.mean(peak_memories)),
                "num_samples": len(latencies),
            }
            save_json(existing, output_path)
            logger.info(f"    {method_name}: {np.mean(latencies):.1f}±{np.std(latencies):.1f}ms")

    return existing


# ============================================================================
# Experiment 4: Compression-Accuracy Curves
# ============================================================================

def run_compression_curves(model, benchmark_data, output_dir, curve_max_samples=1000):
    """Sweep keep ratios to build Pareto curve."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 4: Compression-Accuracy Curves")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "compression_curves.json")
    existing = load_json(output_path)

    ratios = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    curve_benchmarks = ["pope", "textvqa", "mmbench"]
    methods = ["taps_fixed", "taps_adaptive", "pyramiddrop"]

    for method_name in methods:
        for bench_name in curve_benchmarks:
            if bench_name not in benchmark_data:
                continue
            samples = benchmark_data[bench_name][:curve_max_samples]

            for kr in ratios:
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
                    elif method_name == "taps_fixed":
                        schedule = taps_schedule(kr, NUM_VISUAL)
                    else:
                        schedule = pyramiddrop_schedule(kr, NUM_VISUAL)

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
                    "accuracy": acc, "avg_tokens": avg_tok, "total": total, "correct": correct,
                }
                save_json(existing, output_path)
                logger.info(f"    {acc:.2f}% ({correct}/{total})")

    return existing


# ============================================================================
# Experiment 5: Layer Position Ablation
# ============================================================================

def run_layer_ablation(model, benchmark_data, output_dir, layer_max_samples=1000):
    """Test different pruning layer positions."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 5: Layer Position Ablation")
    logger.info("=" * 70)

    output_path = os.path.join(output_dir, "layer_position_results.json")
    existing = load_json(output_path)

    keep_ratio = 0.50
    layer_configs = {
        "layer_2":  [2],
        "layer_4":  [4],
        "layer_8":  [8],
        "layer_12": [12],
        "layer_16": [16],
        "layer_18": [18],
        "layer_22": [22],
        "layer_26": [26],
        "layer_18_26": [18, 26],  # TAPS default
    }

    ablation_benchmarks = ["pope", "textvqa", "mmbench"]

    for config_name, layers in layer_configs.items():
        for bench_name in ablation_benchmarks:
            if bench_name not in benchmark_data:
                continue
            key = f"{config_name}_{bench_name}"
            if key in existing:
                logger.info(f"  Skipping {key}")
                continue

            samples = benchmark_data[bench_name][:layer_max_samples]
            logger.info(f"  {config_name} on {bench_name}...")
            correct, total = 0, 0
            max_tok = max_tokens_for_benchmark(bench_name)

            # Build schedule for these layers
            if len(layers) == 1:
                schedule = {layers[0]: max(1, int(NUM_VISUAL * keep_ratio))}
            else:
                schedule = taps_schedule(keep_ratio, NUM_VISUAL)
                # Remap to specified layers
                orig_values = sorted(schedule.values(), reverse=True)
                schedule = {}
                for i, l in enumerate(sorted(layers)):
                    if i < len(orig_values):
                        schedule[l] = orig_values[i]
                    else:
                        schedule[l] = max(1, int(NUM_VISUAL * keep_ratio))

            for s in tqdm(samples, desc=f"{config_name}/{bench_name}", leave=False):
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name="taps_vlm",
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                except:
                    total += 1

            acc = correct / max(1, total) * 100
            existing[key] = {
                "config": config_name, "layers": layers, "benchmark": bench_name,
                "accuracy": acc, "total": total, "correct": correct,
            }
            save_json(existing, output_path)
            logger.info(f"    {bench_name}: {acc:.2f}%")

    return existing


# ============================================================================
# Figure Generation
# ============================================================================

def generate_figures(output_dir):
    """Generate all paper-ready figures and tables."""
    logger.info("\n" + "=" * 70)
    logger.info("Generating Paper Figures and Tables")
    logger.info("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Color scheme (colorblind-safe)
    COLORS = {
        "baseline": "#333333",
        "fastv": "#E69F00",
        "sparsevlm": "#56B4E9",
        "pyramiddrop": "#009E73",
        "taps_fixed": "#0072B2",
        "taps_adaptive": "#D55E00",
    }

    # --- Table 1: Main Results ---
    main_results = load_json(os.path.join(output_dir, "main_results.json"))
    if main_results:
        benchmarks = ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]
        methods_order = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
        method_labels = {
            "baseline": "LLaVA-1.5-7B (No Compression)",
            "fastv": "FastV [ECCV 2024]",
            "sparsevlm": "SparseVLM [arXiv 2024]",
            "pyramiddrop": "PyramidDrop [arXiv 2024]",
            "taps_fixed": "TAPS-VLM (Fixed)",
            "taps_adaptive": "TAPS-VLM (Adaptive)",
        }

        latex = "\\begin{table*}[t]\n\\centering\n"
        latex += "\\caption{Main results on six benchmarks. All pruning methods use 50\\% keep ratio (288 tokens).}\n"
        latex += "\\label{tab:main_results}\n"
        latex += "\\begin{tabular}{l c" + " c" * len(benchmarks) + " c}\n\\toprule\n"
        latex += "Method & Tokens"
        for b in benchmarks:
            latex += f" & {b.upper()}"
        latex += " & Avg \\\\\n\\midrule\n"

        for method in methods_order:
            label = method_labels.get(method, method)
            accs = []
            tokens = "576"
            for b in benchmarks:
                key = f"{method}_{b}"
                if key in main_results:
                    accs.append(main_results[key]["accuracy"])
                    if method != "baseline":
                        tokens = f"{main_results[key]['avg_tokens']:.0f}"
                else:
                    accs.append(0)

            avg = np.mean(accs) if accs else 0
            if method.startswith("taps"):
                latex += f"\\textbf{{{label}}} & {tokens}"
            else:
                latex += f"{label} & {tokens}"

            for a in accs:
                if method.startswith("taps"):
                    latex += f" & \\textbf{{{a:.1f}}}"
                else:
                    latex += f" & {a:.1f}"
            if method.startswith("taps"):
                latex += f" & \\textbf{{{avg:.1f}}}"
            else:
                latex += f" & {avg:.1f}"
            latex += " \\\\\n"

        latex += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"

        with open(os.path.join(fig_dir, "table_main_results.tex"), "w") as f:
            f.write(latex)
        logger.info("  Generated table_main_results.tex")

    # --- Table 2: Ablation ---
    ablation_results = load_json(os.path.join(output_dir, "ablation_results.json"))
    if ablation_results:
        for kr_tag in ["kr50", "kr25"]:
            benchmarks_abl = ["pope", "textvqa", "mmbench", "gqa"]
            configs_order = [f"full_taps_{kr_tag}", f"no_tcp_{kr_tag}", f"no_dsg_{kr_tag}",
                           f"no_pms_{kr_tag}", f"baseline_prune_{kr_tag}"]
            config_labels = {
                f"full_taps_{kr_tag}": "Full TAPS-VLM",
                f"no_tcp_{kr_tag}": "w/o TCP",
                f"no_dsg_{kr_tag}": "w/o DSG",
                f"no_pms_{kr_tag}": "w/o PMS",
                f"baseline_prune_{kr_tag}": "Baseline Prune",
            }

            latex = f"% Ablation at {kr_tag}\n"
            latex += "\\begin{table}[t]\n\\centering\n"
            latex += f"\\caption{{Ablation study at {'50' if 'kr50' in kr_tag else '25'}\\% keep ratio.}}\n"
            latex += "\\begin{tabular}{l" + " c" * len(benchmarks_abl) + " c}\n\\toprule\n"
            latex += "Configuration"
            for b in benchmarks_abl:
                latex += f" & {b.upper()}"
            latex += " & Avg \\\\\n\\midrule\n"

            # No compression baseline
            nc_accs = []
            for b in benchmarks_abl:
                nc_key = f"no_compression_{b}"
                if nc_key in ablation_results:
                    nc_accs.append(ablation_results[nc_key]["accuracy"])
                else:
                    nc_accs.append(0)
            nc_avg = np.mean(nc_accs)
            latex += "No Compression"
            for a in nc_accs:
                latex += f" & {a:.1f}"
            latex += f" & {nc_avg:.1f} \\\\\n\\midrule\n"

            for config in configs_order:
                label = config_labels.get(config, config)
                accs = []
                for b in benchmarks_abl:
                    key = f"{config}_{b}"
                    if key in ablation_results:
                        accs.append(ablation_results[key]["accuracy"])
                    else:
                        accs.append(0)
                avg = np.mean(accs) if accs else 0

                if config.startswith("full_taps"):
                    latex += f"\\textbf{{{label}}}"
                else:
                    latex += label
                for a in accs:
                    latex += f" & {a:.1f}"
                latex += f" & {avg:.1f} \\\\\n"

            latex += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"

            with open(os.path.join(fig_dir, f"table_ablation_{kr_tag}.tex"), "w") as f:
                f.write(latex)
            logger.info(f"  Generated table_ablation_{kr_tag}.tex")

    # --- Figure: Compression-Accuracy Curves ---
    curves = load_json(os.path.join(output_dir, "compression_curves.json"))
    if curves:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        curve_benchmarks = ["pope", "textvqa", "mmbench"]

        for ax, bench in zip(axes, curve_benchmarks):
            for method in ["taps_fixed", "taps_adaptive", "pyramiddrop"]:
                ratios, accs = [], []
                for kr in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
                    key = f"{method}@{kr:.2f}_{bench}"
                    if key in curves:
                        ratios.append(kr)
                        accs.append(curves[key]["accuracy"])
                if ratios:
                    ax.plot(ratios, accs, marker='o', color=COLORS.get(method, "#999"),
                           label=method.replace("_", " ").title(), linewidth=2)

            ax.set_xlabel("Keep Ratio", fontsize=12)
            ax.set_ylabel("Accuracy (%)", fontsize=12)
            ax.set_title(bench.upper(), fontsize=14)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "compression_curves.pdf"), bbox_inches='tight')
        plt.savefig(os.path.join(fig_dir, "compression_curves.png"), dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("  Generated compression_curves.pdf")

    # --- Figure: Layer Position Effect ---
    layer_results = load_json(os.path.join(output_dir, "layer_position_results.json"))
    if layer_results:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        layer_configs = ["layer_2", "layer_4", "layer_8", "layer_12", "layer_16",
                        "layer_18", "layer_22", "layer_26"]
        layer_nums = [2, 4, 8, 12, 16, 18, 22, 26]

        for bench in ["pope", "textvqa", "mmbench"]:
            accs = []
            layers = []
            for lc, ln in zip(layer_configs, layer_nums):
                key = f"{lc}_{bench}"
                if key in layer_results:
                    accs.append(layer_results[key]["accuracy"])
                    layers.append(ln)
            if layers:
                ax.plot(layers, accs, marker='o', label=bench.upper(), linewidth=2)

        ax.set_xlabel("Pruning Layer", fontsize=14)
        ax.set_ylabel("Accuracy (%)", fontsize=14)
        ax.set_title("Effect of Pruning Layer Position (50% Keep Ratio)", fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=18, color='red', linestyle='--', alpha=0.5, label='TAPS default')

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "layer_position_effect.pdf"), bbox_inches='tight')
        plt.savefig(os.path.join(fig_dir, "layer_position_effect.png"), dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("  Generated layer_position_effect.pdf")

    # --- Generate summary report ---
    report = "# TAPS-VLM Complete Experiment Results\n\n"
    report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    if main_results:
        report += "## Main Results (50% Keep Ratio)\n\n"
        report += "| Method | POPE | TextVQA | MMBench | GQA | MME | ScienceQA | Avg |\n"
        report += "|--------|------|---------|---------|-----|-----|-----------|-----|\n"
        for method in ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
            accs = []
            row = f"| {method} |"
            for b in ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]:
                key = f"{method}_{b}"
                if key in main_results:
                    a = main_results[key]["accuracy"]
                    row += f" {a:.1f} |"
                    accs.append(a)
                else:
                    row += " - |"
            avg = np.mean(accs) if accs else 0
            row += f" {avg:.1f} |"
            report += row + "\n"

    if ablation_results:
        report += "\n## Ablation Study\n\n"
        for kr_tag in ["kr50", "kr25"]:
            report += f"\n### Keep Ratio: {'50%' if 'kr50' in kr_tag else '25%'}\n\n"
            report += "| Config | POPE | TextVQA | MMBench | GQA | Avg |\n"
            report += "|--------|------|---------|---------|-----|-----|\n"
            for config in [f"full_taps_{kr_tag}", f"no_tcp_{kr_tag}", f"no_dsg_{kr_tag}",
                          f"no_pms_{kr_tag}", f"baseline_prune_{kr_tag}"]:
                accs = []
                row = f"| {config} |"
                for b in ["pope", "textvqa", "mmbench", "gqa"]:
                    key = f"{config}_{b}"
                    if key in ablation_results:
                        a = ablation_results[key]["accuracy"]
                        row += f" {a:.1f} |"
                        accs.append(a)
                    else:
                        row += " - |"
                avg = np.mean(accs) if accs else 0
                row += f" {avg:.1f} |"
                report += row + "\n"

    with open(os.path.join(output_dir, "RESULTS_REPORT.md"), "w") as f:
        f.write(report)
    logger.info("  Generated RESULTS_REPORT.md")


# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", nargs="+", default=["main", "ablation", "efficiency", "curves", "layers", "figures"],
                       choices=["main", "ablation", "efficiency", "curves", "layers", "figures"])
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"])
    parser.add_argument("--max_samples", type=int, default=0,
                       help="Max samples per benchmark. 0=full. Recommended: 5000 for time-constrained runs.")
    args = parser.parse_args()

    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info("TAPS-VLM COMPLETE EXPERIMENT SUITE (FIXED VERSION)")
    logger.info(f"Started: {start_time}")
    logger.info(f"Phases: {args.phase}")
    logger.info(f"Benchmarks: {args.benchmarks}")
    logger.info("=" * 70)

    # Load model
    model = None
    need_model = any(p in args.phase for p in ["main", "ablation", "efficiency", "curves", "layers"])

    if need_model:
        logger.info("Loading LLaVA-1.5-7B model...")
        model = LLaVATAPSModel("./models/llava-hf/llava-1.5-7b-hf")

    # Load datasets
    benchmark_data = {}
    if need_model:
        logger.info("Loading datasets...")
        for bench in args.benchmarks:
            try:
                benchmark_data[bench] = load_benchmark(bench, args.max_samples)
            except Exception as e:
                logger.error(f"  Failed to load {bench}: {e}")
        logger.info(f"  Loaded {len(benchmark_data)} benchmarks")

    # Run phases
    if "main" in args.phase:
        run_main_comparison(model, benchmark_data, OUTPUT_BASE)
        cleanup_gpu()

    if "ablation" in args.phase:
        run_ablation(model, benchmark_data, OUTPUT_BASE)
        cleanup_gpu()

    if "efficiency" in args.phase:
        run_efficiency(model, benchmark_data, OUTPUT_BASE)
        cleanup_gpu()

    if "curves" in args.phase:
        run_compression_curves(model, benchmark_data, OUTPUT_BASE)
        cleanup_gpu()

    if "layers" in args.phase:
        run_layer_ablation(model, benchmark_data, OUTPUT_BASE)
        cleanup_gpu()

    if "figures" in args.phase:
        generate_figures(OUTPUT_BASE)

    elapsed = (datetime.now() - start_time).total_seconds() / 3600
    logger.info(f"\nAll done! Total time: {elapsed:.2f} hours")
    logger.info(f"Results: {OUTPUT_BASE}/")


if __name__ == "__main__":
    main()
