#!/usr/bin/env python3
"""
Proper ablation study for the ACTUAL TAPS-VLM method (progressive KV-cache pruning).

This ablates the components of the real inference pipeline in llava_taps_integration.py:
  1. Full TAPS-VLM (all components)
  2. Without TCP (fixed keep_ratio instead of adaptive)
  3. Without context distillation
  4. Without accumulated importance (single-layer attention only)
  5. Without ViT prior
  6. Single-stage pruning (layer 18 only) vs two-stage (18 + 26)
  7. Different pruning layer positions

All ablations use POPE (full 9K) and optionally TextVQA (full 5K) for evaluation.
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

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# Dataset loading (reuse from run_baseline_comparison)
# ============================================================================

def load_benchmark(benchmark: str, max_samples: int = 0, cache_dir: str = "./data"):
    """Load a single benchmark dataset."""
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

    logger.info(f"Loaded {len(samples)} {benchmark} samples")
    return samples


def check_answer(pred: str, gt, benchmark: str) -> bool:
    """Check if prediction matches ground truth."""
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
# Ablation configurations
# ============================================================================

ABLATION_CONFIGS = {
    "full_taps": {
        "description": "Full TAPS-VLM (adaptive TCP + context distill + accumulated importance + ViT prior + 2-stage)",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [18, 26],
        "importance_sample_layers": [4, 8, 12, 16, 20, 24],
    },
    "no_tcp": {
        "description": "Without TCP: fixed keep_ratio=0.50 at layers [18, 26]",
        "use_tcp": False,
        "fixed_keep_ratio": 0.50,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [18, 26],
        "importance_sample_layers": [4, 8, 12, 16, 20, 24],
    },
    "no_context_distill": {
        "description": "Without context distillation",
        "use_tcp": True,
        "use_context_distill": False,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [18, 26],
        "importance_sample_layers": [4, 8, 12, 16, 20, 24],
    },
    "no_accumulated": {
        "description": "Without accumulated importance (single-layer attention only)",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": False,
        "use_vit_prior": True,
        "pruning_layers": [18, 26],
        "importance_sample_layers": [],  # No sampling at intermediate layers
    },
    "no_vit_prior": {
        "description": "Without ViT CLS→patch attention prior",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": False,
        "pruning_layers": [18, 26],
        "importance_sample_layers": [4, 8, 12, 16, 20, 24],
    },
    "single_stage": {
        "description": "Single-stage pruning at layer 18 only (no progressive)",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [18],
        "importance_sample_layers": [4, 8, 12, 16],
    },
    "early_pruning": {
        "description": "Early pruning at layers [2] (FastV-style timing)",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [2],
        "importance_sample_layers": [],
    },
    "mid_pruning": {
        "description": "Mid pruning at layers [8, 16, 24] (PyramidDrop-style timing)",
        "use_tcp": True,
        "use_context_distill": True,
        "use_accumulated": True,
        "use_vit_prior": True,
        "pruning_layers": [8, 16, 24],
        "importance_sample_layers": [4, 8, 12, 16, 20],
    },
}


# ============================================================================
# Modified generate function for ablation
# ============================================================================

@torch.no_grad()
def generate_ablation(
    model: LLaVATAPSModel,
    image: Image.Image,
    prompt: str,
    config: dict,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Generate with specific ablation configuration."""
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    # Determine schedule
    if config.get("use_tcp", True):
        complexity = keyword_predict_complexity(prompt)
        schedule = complexity_to_schedule(complexity, num_visual, config["pruning_layers"])
    else:
        keep_ratio = config.get("fixed_keep_ratio", 0.50)
        # Create fixed schedule
        schedule = {}
        pruning_layers = config["pruning_layers"]
        if len(pruning_layers) == 1:
            schedule[pruning_layers[0]] = max(1, int(num_visual * keep_ratio))
        elif len(pruning_layers) == 2:
            stage1_keep = keep_ratio + (1 - keep_ratio) * 0.6
            schedule[pruning_layers[0]] = max(1, int(num_visual * stage1_keep))
            schedule[pruning_layers[1]] = max(1, int(num_visual * keep_ratio))
        else:
            # Progressive: each stage keeps fraction
            num_stages = len(pruning_layers)
            for i, layer in enumerate(pruning_layers):
                frac = keep_ratio + (1 - keep_ratio) * (1 - (i + 1) / num_stages)
                schedule[layer] = max(1, int(num_visual * frac))
            # Last stage hits target
            schedule[pruning_layers[-1]] = max(1, int(num_visual * keep_ratio))

    if not schedule:
        # Baseline
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    # Get embeddings
    use_vit = config.get("use_vit_prior", True)
    if use_vit:
        inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
    else:
        inputs_embeds = model._get_inputs_embeds(inputs, return_vit_importance=False)
        vit_importance = None

    # Create pruner with ablation settings
    pruner = ProgressivePruner(
        pruning_layers=config["pruning_layers"],
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=config.get("importance_sample_layers", []),
    )

    # Override context distillation if disabled
    original_distill = pruner._context_distill
    if not config.get("use_context_distill", True):
        pruner._context_distill = lambda hs, imp, ki, vs, ve, distill_weight=0.15: hs

    # Override accumulated importance if disabled
    if not config.get("use_accumulated", True):
        # Monkey-patch: set importance_sample_layers to empty so only pruning layers compute importance
        pruner.importance_sample_layers = []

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

    # Restore
    if not config.get("use_context_distill", True):
        pruner._context_distill = original_distill

    # Generate
    eos_token_id = model.processor.tokenizer.eos_token_id or 2
    answer_ids = pruner.generate(
        model.model, past_key_values, hidden_states, position_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    answer = model.processor.tokenizer.decode(answer_ids[0], skip_special_tokens=True).strip()

    final_tokens = num_visual
    for layer in sorted(schedule.keys()):
        final_tokens = min(final_tokens, schedule[layer])

    return {"answer": answer, "kept_tokens": final_tokens, "schedule": schedule}


# ============================================================================
# Main ablation runner
# ============================================================================

def run_ablation(
    model: LLaVATAPSModel,
    benchmarks: Dict[str, List[Dict]],
    output_dir: str,
    configs: Dict[str, dict] = None,
):
    """Run all ablation configurations on all benchmarks."""
    if configs is None:
        configs = ABLATION_CONFIGS

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # Also run baseline (no compression)
    logger.info("\n=== Running Baseline (no compression) ===")
    baseline_results = {}
    for bench_name, samples in benchmarks.items():
        correct = 0
        total = 0
        max_tok = max_tokens_for_benchmark(bench_name)
        for s in tqdm(samples, desc=f"baseline/{bench_name}"):
            try:
                answer = model.generate_baseline(s["image"], s["question"], max_new_tokens=max_tok)
                if check_answer(answer, s["answer"], bench_name):
                    correct += 1
                total += 1
            except Exception as e:
                total += 1
        acc = correct / max(1, total) * 100
        baseline_results[bench_name] = {"accuracy": acc, "total": total, "correct": correct, "avg_tokens": 576}
        logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total})")

    results["baseline"] = {"config": {"description": "No compression"}, "benchmarks": baseline_results}

    # Run each ablation config
    for config_name, config in configs.items():
        logger.info(f"\n=== Running ablation: {config_name} ===")
        logger.info(f"  Description: {config['description']}")

        config_results = {}
        for bench_name, samples in benchmarks.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench_name)

            for s in tqdm(samples, desc=f"{config_name}/{bench_name}"):
                try:
                    result = generate_ablation(
                        model, s["image"], s["question"],
                        config=config,
                        max_new_tokens=max_tok,
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else 576
            config_results[bench_name] = {
                "accuracy": acc, "total": total, "correct": correct, "avg_tokens": avg_tok,
            }
            logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

        results[config_name] = {"config": config, "benchmarks": config_results}

        # Save intermediate results
        with open(os.path.join(output_dir, "ablation_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # Print summary table
    print_ablation_table(results, list(benchmarks.keys()))

    return results


def print_ablation_table(results: Dict, benchmarks: List[str]):
    """Print formatted ablation results table."""
    print("\n" + "=" * 100)
    print("ABLATION STUDY RESULTS")
    print("=" * 100)

    header = f"{'Configuration':<25} {'Tokens':>6}"
    for b in benchmarks:
        header += f" {b:>10}"
    header += f" {'Avg':>10} {'Δ':>8}"
    print(header)
    print("-" * 100)

    baseline_avg = None
    for name, data in results.items():
        bench_data = data["benchmarks"]
        accs = [bench_data[b]["accuracy"] for b in benchmarks if b in bench_data]
        avg_acc = np.mean(accs) if accs else 0
        avg_tok = np.mean([bench_data[b].get("avg_tokens", 576) for b in benchmarks if b in bench_data])

        if name == "baseline":
            baseline_avg = avg_acc
            delta = "-"
        else:
            delta = f"{avg_acc - baseline_avg:+.2f}%" if baseline_avg else "-"

        row = f"{name:<25} {avg_tok:>6.0f}"
        for b in benchmarks:
            if b in bench_data:
                row += f" {bench_data[b]['accuracy']:>9.2f}%"
            else:
                row += f" {'N/A':>10}"
        row += f" {avg_acc:>9.2f}%"
        row += f" {delta:>8}"
        print(row)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ablation study for TAPS-VLM actual method")
    parser.add_argument("--benchmarks", nargs="+", default=["pope"])
    parser.add_argument("--max_samples", type=int, default=0, help="0 for full dataset")
    parser.add_argument("--output_dir", default="experiments/ablation_actual")
    parser.add_argument("--configs", nargs="+", default=None,
                       help="Specific configs to run (default: all)")
    args = parser.parse_args()

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading datasets...")
    benchmarks = {}
    for bench in args.benchmarks:
        benchmarks[bench] = load_benchmark(bench, args.max_samples)

    if args.configs:
        configs = {k: ABLATION_CONFIGS[k] for k in args.configs if k in ABLATION_CONFIGS}
    else:
        configs = ABLATION_CONFIGS

    logger.info(f"Running ablation: {len(configs)} configs × {len(benchmarks)} benchmarks")
    run_ablation(model, benchmarks, args.output_dir, configs)
