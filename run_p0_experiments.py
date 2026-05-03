"""
P0 Experiments for A-tier Conference Submission

1. Compression Rate Sweep — accuracy vs token reduction tradeoff
2. 13B Model Evaluation — multi-model generalization
3. Systematic Ablation — TCP / CD / pruning layer / importance

Usage:
    python run_p0_experiments.py --experiment sweep
    python run_p0_experiments.py --experiment ablation
    python run_p0_experiments.py --experiment eval_13b
    python run_p0_experiments.py --experiment attention_entropy
"""

import os
import sys
import json
import time
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional, Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    complexity_to_schedule,
    keyword_predict_complexity,
)

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_benchmarks(data_dir, benchmarks, max_samples):
    """Load benchmark datasets."""
    from run_sota_comparison import load_all_datasets
    return load_all_datasets(data_dir, max_samples, benchmarks)


def evaluate_sample(benchmark, prediction, ground_truth):
    """Evaluate a single prediction."""
    from run_sota_comparison import evaluate_sample as _eval
    return _eval(benchmark, prediction, ground_truth)


def _max_tokens(benchmark):
    if benchmark in ("pope", "mme"):
        return 16
    if benchmark in ("mmbench", "scienceqa"):
        return 16
    return 128


def run_taps_with_schedule(model, sample, benchmark, schedule):
    """Run TAPS-VLM with a forced schedule."""
    inputs = model._prepare_inputs(sample["image"], sample["question"])
    v_start, v_end, actual_num_visual = model._find_visual_range(inputs["input_ids"])
    inputs_embeds = model._get_inputs_embeds(inputs)

    # Scale schedule to actual num visual tokens
    scaled_schedule = {}
    for layer, count in schedule.items():
        ratio = count / 576.0
        scaled_schedule[layer] = max(1, int(actual_num_visual * ratio))

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=model.device, dtype=torch.long,
    )

    past_kv, hidden, pos_ids, stats = model.pruner.prefill(
        model.model, inputs_embeds, v_start, v_end,
        scaled_schedule, attention_mask,
    )

    eos_id = model.processor.tokenizer.eos_token_id or 2
    gen_ids = model.pruner.generate(
        model.model, past_kv, hidden, pos_ids,
        max_new_tokens=_max_tokens(benchmark), eos_token_id=eos_id,
    )

    answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    final_tokens = scaled_schedule[max(scaled_schedule.keys())]
    return answer, final_tokens


def run_faithful_pruning(model, sample, benchmark, pruning_layer, keep_ratio):
    """Run faithful single-pass pruning at a specific layer."""
    inputs = model._prepare_inputs(sample["image"], sample["question"])
    v_start, v_end, actual_num_visual = model._find_visual_range(inputs["input_ids"])
    inputs_embeds = model._get_inputs_embeds(inputs)

    keep_count = max(1, int(actual_num_visual * keep_ratio))
    schedule = {pruning_layer: keep_count}

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=model.device, dtype=torch.long,
    )

    old_layers = model.pruner.pruning_layers
    old_sample = model.pruner.importance_sample_layers
    model.pruner.pruning_layers = [pruning_layer]
    model.pruner.importance_sample_layers = list(range(0, pruning_layer + 1))

    try:
        past_kv, hidden, pos_ids, stats = model.pruner.prefill(
            model.model, inputs_embeds, v_start, v_end,
            schedule, attention_mask,
        )

        eos_id = model.processor.tokenizer.eos_token_id or 2
        gen_ids = model.pruner.generate(
            model.model, past_kv, hidden, pos_ids,
            max_new_tokens=_max_tokens(benchmark), eos_token_id=eos_id,
        )
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    finally:
        model.pruner.pruning_layers = old_layers
        model.pruner.importance_sample_layers = old_sample

    return answer, keep_count


def evaluate_config(model, datasets, benchmarks, eval_fn, desc="eval"):
    """Evaluate a config across benchmarks. eval_fn(model, sample, benchmark) -> (answer, tokens)"""
    results = {}
    for bm in benchmarks:
        if bm not in datasets:
            continue
        correct = 0
        total = 0
        for sample in tqdm(datasets[bm], desc=f"{desc}/{bm}"):
            try:
                answer, tokens = eval_fn(model, sample, bm)
                if evaluate_sample(bm, answer, sample["answer"]):
                    correct += 1
                total += 1
            except Exception as e:
                total += 1
        score = correct / max(total, 1) * 100.0
        results[bm] = score
        logger.info(f"  {bm}: {score:.1f}% ({correct}/{total})")
    results["avg"] = np.mean([results[b] for b in benchmarks if b in results])
    return results


# ===========================================================================
# Experiment 1: Compression Rate Sweep
# ===========================================================================

def run_compression_sweep(model_path, data_dir, output_dir, max_samples=200):
    """Sweep compression rates for TAPS-VLM and faithful FastV."""
    benchmarks = ["pope", "textvqa", "mmbench"]
    datasets = load_benchmarks(data_dir, benchmarks, max_samples)

    model = LLaVATAPSModel(model_path, tcp_checkpoint="./checkpoints/tcp_light.pt")

    # Define sweep points: (description, final_keep_ratio)
    # TAPS-VLM two-stage: layer 18 does light pruning, layer 26 does main pruning
    taps_configs = [
        # (name, layer_18_keep, layer_26_keep)
        ("taps_95%", 0.98, 0.95),   # ~5% reduction
        ("taps_90%", 0.97, 0.90),   # ~10% reduction
        ("taps_80%", 0.95, 0.80),   # ~20% reduction
        ("taps_70%", 0.92, 0.70),   # ~30% reduction
        ("taps_60%", 0.88, 0.60),   # ~40% reduction
        ("taps_50%", 0.82, 0.50),   # ~50% reduction
        ("taps_40%", 0.75, 0.40),   # ~60% reduction
        ("taps_30%", 0.65, 0.30),   # ~70% reduction
    ]

    # FastV faithful: single pruning at layer 2
    fastv_configs = [
        ("fastv_90%", 0.90),
        ("fastv_80%", 0.80),
        ("fastv_70%", 0.70),
        ("fastv_60%", 0.60),
        ("fastv_50%", 0.50),
        ("fastv_40%", 0.40),
        ("fastv_30%", 0.30),
    ]

    all_results = {}

    # Baseline
    logger.info("=== Baseline ===")
    def baseline_fn(m, s, bm):
        inputs = m._prepare_inputs(s["image"], s["question"])
        out = m.model.generate(**inputs, max_new_tokens=_max_tokens(bm), do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        ans = m.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return ans, 576
    baseline_results = evaluate_config(model, datasets, benchmarks, baseline_fn, "baseline")
    all_results["baseline"] = {"tokens": 576, "keep_ratio": 1.0, **baseline_results}

    # TAPS-VLM sweep
    for name, keep18, keep26 in taps_configs:
        logger.info(f"\n=== {name} (layer18={keep18:.0%}, layer26={keep26:.0%}) ===")
        schedule = {
            18: int(576 * keep18),
            26: int(576 * keep26),
        }
        final_tokens = schedule[26]

        def taps_fn(m, s, bm, sched=schedule):
            return run_taps_with_schedule(m, s, bm, sched)

        results = evaluate_config(model, datasets, benchmarks, taps_fn, name)
        all_results[name] = {"tokens": final_tokens, "keep_ratio": keep26, **results}

    # FastV faithful sweep
    for name, keep_ratio in fastv_configs:
        logger.info(f"\n=== {name} (layer2, keep={keep_ratio:.0%}) ===")

        def fastv_fn(m, s, bm, kr=keep_ratio):
            return run_faithful_pruning(m, s, bm, pruning_layer=2, keep_ratio=kr)

        results = evaluate_config(model, datasets, benchmarks, fastv_fn, name)
        final_tokens = int(576 * keep_ratio)
        all_results[name] = {"tokens": final_tokens, "keep_ratio": keep_ratio, **results}

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "compression_sweep.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    logger.info("\n" + "=" * 90)
    logger.info("Compression Sweep Results")
    logger.info("=" * 90)
    logger.info(f"{'Method':<20} {'Keep%':>6} {'Tokens':>7} {'POPE':>7} {'TextVQA':>8} {'MMBench':>8} {'Avg':>7}")
    logger.info("-" * 90)
    for name, r in all_results.items():
        kr = r.get("keep_ratio", 1.0)
        logger.info(f"{name:<20} {kr:>5.0%} {r['tokens']:>7} "
                     f"{r.get('pope', 0):>7.1f} {r.get('textvqa', 0):>8.1f} "
                     f"{r.get('mmbench', 0):>8.1f} {r.get('avg', 0):>7.1f}")

    del model
    torch.cuda.empty_cache()
    return all_results


# ===========================================================================
# Experiment 2: Ablation Study
# ===========================================================================

def run_ablation(model_path, data_dir, output_dir, max_samples=200):
    """Systematic ablation experiments."""
    benchmarks = ["pope", "textvqa", "mmbench"]
    datasets = load_benchmarks(data_dir, benchmarks, max_samples)

    all_ablation = {}

    # --- Ablation 1: TCP method ---
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 1: TCP Method")
    logger.info("=" * 60)

    tcp_configs = [
        ("tcp_keyword", None),          # keyword heuristic (no checkpoint)
        ("tcp_learned", "./checkpoints/tcp_light.pt"),  # learned TCP
    ]

    for tcp_name, tcp_ckpt in tcp_configs:
        model = LLaVATAPSModel(model_path, tcp_checkpoint=tcp_ckpt)

        def taps_fn(m, s, bm):
            result = m.generate_with_compression(s["image"], s["question"],
                                                  max_new_tokens=_max_tokens(bm))
            return result["answer"], result.get("kept_tokens", 576)

        results = evaluate_config(model, datasets, benchmarks, taps_fn, tcp_name)
        all_ablation[tcp_name] = results
        del model
        torch.cuda.empty_cache()

    # Fixed complexity values
    for fixed_c in [0.3, 0.5, 0.7, 0.9]:
        name = f"tcp_fixed_{fixed_c}"
        model = LLaVATAPSModel(model_path)
        schedule = complexity_to_schedule(fixed_c, 576, pruning_layers=[18, 26])

        def fixed_fn(m, s, bm, sched=schedule):
            return run_taps_with_schedule(m, s, bm, sched)

        results = evaluate_config(model, datasets, benchmarks, fixed_fn, name)
        all_ablation[name] = results
        del model
        torch.cuda.empty_cache()

    # --- Ablation 2: Context Distillation ---
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 2: Context Distillation Method")
    logger.info("=" * 60)

    # No CD
    model = LLaVATAPSModel(model_path, tcp_checkpoint="./checkpoints/tcp_light.pt")

    # Save original _context_distill
    original_cd = model.pruner._context_distill

    # Replace with no-op
    def noop_cd(hidden_states, importance, keep_indices, v_start, v_end, distill_weight=0.15):
        return hidden_states
    model.pruner._context_distill = noop_cd

    def taps_fn_nocd(m, s, bm):
        result = m.generate_with_compression(s["image"], s["question"],
                                              max_new_tokens=_max_tokens(bm))
        return result["answer"], result.get("kept_tokens", 576)

    results_nocd = evaluate_config(model, datasets, benchmarks, taps_fn_nocd, "cd_none")
    all_ablation["cd_none"] = results_nocd

    # Restore and test with CD (already the default)
    model.pruner._context_distill = original_cd
    def taps_fn_cd(m, s, bm):
        result = m.generate_with_compression(s["image"], s["question"],
                                              max_new_tokens=_max_tokens(bm))
        return result["answer"], result.get("kept_tokens", 576)
    results_cd = evaluate_config(model, datasets, benchmarks, taps_fn_cd, "cd_nearest_neighbor")
    all_ablation["cd_nearest_neighbor"] = results_cd

    del model
    torch.cuda.empty_cache()

    # --- Ablation 3: Pruning Layers ---
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 3: Pruning Layer Selection")
    logger.info("=" * 60)

    layer_configs = [
        ("layers_4_12", [4, 12]),
        ("layers_8_16", [8, 16]),
        ("layers_12_20", [12, 20]),
        ("layers_16_24", [16, 24]),
        ("layers_18_26", [18, 26]),   # our default
        ("layers_22_28", [22, 28]),
    ]

    for layer_name, layers in layer_configs:
        model = LLaVATAPSModel(model_path, pruning_layers=layers,
                                tcp_checkpoint="./checkpoints/tcp_light.pt")

        def taps_fn_layer(m, s, bm):
            result = m.generate_with_compression(s["image"], s["question"],
                                                  max_new_tokens=_max_tokens(bm))
            return result["answer"], result.get("kept_tokens", 576)

        results = evaluate_config(model, datasets, benchmarks, taps_fn_layer, layer_name)
        all_ablation[layer_name] = results
        del model
        torch.cuda.empty_cache()

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "ablation.json"), "w") as f:
        json.dump(all_ablation, f, indent=2)

    # Print summary
    logger.info("\n" + "=" * 70)
    logger.info("ABLATION SUMMARY")
    logger.info("=" * 70)
    logger.info(f"{'Config':<25} {'POPE':>7} {'TextVQA':>8} {'MMBench':>8} {'Avg':>7}")
    logger.info("-" * 70)
    for name, r in all_ablation.items():
        logger.info(f"{name:<25} {r.get('pope', 0):>7.1f} {r.get('textvqa', 0):>8.1f} "
                     f"{r.get('mmbench', 0):>8.1f} {r.get('avg', 0):>7.1f}")

    return all_ablation


# ===========================================================================
# Experiment 3: 13B Model Evaluation
# ===========================================================================

def run_13b_eval(model_path_13b, data_dir, output_dir, max_samples=500):
    """Evaluate on LLaVA-1.5-13B."""
    benchmarks = ["pope", "textvqa", "mmbench", "scienceqa", "mme"]
    datasets = load_benchmarks(data_dir, benchmarks, max_samples)

    # First train TCP for 13B (hidden_dim=5120)
    tcp_path_13b = "./checkpoints/tcp_light_13b.pt"
    if not os.path.exists(tcp_path_13b):
        logger.info("Training TCP for 13B model...")
        os.system(f"python3 scripts/train_tcp.py --model_path {model_path_13b} "
                   f"--data_dir {data_dir} --save_path {tcp_path_13b} "
                   f"--epochs 10 --batch_size 64 --lr 1e-3 --light")
        logger.info("TCP training done")

    all_results = {}

    # Methods to test: baseline, taps_vlm, fastv_faithful
    # Baseline
    logger.info("\n=== 13B Baseline ===")
    model = LLaVATAPSModel(model_path_13b, tcp_checkpoint=tcp_path_13b)

    def baseline_fn(m, s, bm):
        inputs = m._prepare_inputs(s["image"], s["question"])
        out = m.model.generate(**inputs, max_new_tokens=_max_tokens(bm), do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        ans = m.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return ans, 576
    baseline = evaluate_config(model, datasets, benchmarks, baseline_fn, "13b_baseline")
    all_results["baseline_13b"] = {"tokens": 576, **baseline}

    # TAPS-VLM
    logger.info("\n=== 13B TAPS-VLM ===")
    def taps_fn(m, s, bm):
        result = m.generate_with_compression(s["image"], s["question"],
                                              max_new_tokens=_max_tokens(bm))
        return result["answer"], result.get("kept_tokens", 576)
    taps = evaluate_config(model, datasets, benchmarks, taps_fn, "13b_taps_vlm")
    all_results["taps_vlm_13b"] = taps

    # FastV faithful (single-pass layer 2)
    logger.info("\n=== 13B FastV Faithful ===")
    def fastv_fn(m, s, bm):
        return run_faithful_pruning(m, s, bm, pruning_layer=2, keep_ratio=0.35)
    fastv = evaluate_config(model, datasets, benchmarks, fastv_fn, "13b_fastv")
    all_results["fastv_faithful_13b"] = fastv

    del model
    torch.cuda.empty_cache()

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "eval_13b.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info("\n" + "=" * 80)
    logger.info("13B RESULTS")
    logger.info("=" * 80)
    for name, r in all_results.items():
        logger.info(f"{name}: {r}")

    return all_results


# ===========================================================================
# Experiment 4: Attention Entropy Analysis
# ===========================================================================

def run_attention_entropy(model_path, data_dir, output_dir, max_samples=50):
    """Analyze attention entropy per layer to show why early-layer pruning fails."""
    benchmarks = ["pope", "textvqa"]
    datasets = load_benchmarks(data_dir, benchmarks, max_samples)

    model = LLaVATAPSModel(model_path)

    # Collect attention entropy per layer
    layer_entropies = {i: [] for i in range(32)}

    for bm in benchmarks:
        if bm not in datasets:
            continue
        for sample in tqdm(datasets[bm][:max_samples], desc=f"entropy/{bm}"):
            try:
                inputs = model._prepare_inputs(sample["image"], sample["question"])
                v_start, v_end, actual_num_visual = model._find_visual_range(inputs["input_ids"])

                with torch.no_grad():
                    outputs = model.model(**inputs, output_attentions=True, return_dict=True)

                for layer_idx, attn in enumerate(outputs.attentions):
                    # attn: [B, H, S, S]
                    # Get attention FROM text tokens TO visual tokens
                    # Text tokens are after visual tokens
                    text_start = v_end
                    if text_start >= attn.shape[2]:
                        continue
                    # Attention of text tokens over visual tokens
                    text_to_visual = attn[0, :, text_start:, v_start:v_end]  # [H, T, V]
                    # Average over heads and text tokens
                    attn_dist = text_to_visual.mean(dim=(0, 1))  # [V]
                    # Normalize
                    attn_dist = attn_dist / (attn_dist.sum() + 1e-8)
                    # Compute entropy
                    entropy = -(attn_dist * torch.log(attn_dist + 1e-8)).sum().item()
                    max_entropy = np.log(actual_num_visual)
                    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
                    layer_entropies[layer_idx].append(normalized_entropy)
            except Exception as e:
                logger.warning(f"Error: {e}")

    # Summarize
    entropy_summary = {}
    for layer_idx in range(32):
        vals = layer_entropies[layer_idx]
        if vals:
            entropy_summary[str(layer_idx)] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }

    del model
    torch.cuda.empty_cache()

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "attention_entropy.json"), "w") as f:
        json.dump(entropy_summary, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("Attention Entropy per Layer (normalized, 1.0 = uniform)")
    logger.info("=" * 60)
    for layer_idx in range(32):
        s = entropy_summary.get(str(layer_idx), {})
        mean = s.get("mean", 0)
        bar = "#" * int(mean * 40)
        marker = " <-- prune here" if layer_idx in (2, 18, 26) else ""
        logger.info(f"  Layer {layer_idx:2d}: {mean:.4f} {bar}{marker}")

    return entropy_summary


# ===========================================================================
# Main
# ===========================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        choices=["sweep", "ablation", "eval_13b", "attention_entropy", "all"])
    parser.add_argument("--model_path", type=str, default="./models/llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--model_path_13b", type=str, default="./models/llava-hf/llava-1.5-13b-hf")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/p0")
    parser.add_argument("--max_samples", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    start = time.time()

    if args.experiment in ("sweep", "all"):
        logger.info("=" * 60)
        logger.info("EXPERIMENT 1: COMPRESSION RATE SWEEP")
        logger.info("=" * 60)
        run_compression_sweep(args.model_path, args.data_dir,
                              os.path.join(args.output_dir, "sweep"),
                              max_samples=args.max_samples)

    if args.experiment in ("ablation", "all"):
        logger.info("=" * 60)
        logger.info("EXPERIMENT 2: ABLATION STUDY")
        logger.info("=" * 60)
        run_ablation(args.model_path, args.data_dir,
                     os.path.join(args.output_dir, "ablation"),
                     max_samples=args.max_samples)

    if args.experiment in ("eval_13b", "all"):
        logger.info("=" * 60)
        logger.info("EXPERIMENT 3: 13B EVALUATION")
        logger.info("=" * 60)
        run_13b_eval(args.model_path_13b, args.data_dir,
                     os.path.join(args.output_dir, "13b"),
                     max_samples=args.max_samples)

    if args.experiment in ("attention_entropy", "all"):
        logger.info("=" * 60)
        logger.info("EXPERIMENT 4: ATTENTION ENTROPY ANALYSIS")
        logger.info("=" * 60)
        run_attention_entropy(args.model_path, args.data_dir,
                              os.path.join(args.output_dir, "entropy"),
                              max_samples=50)

    elapsed = time.time() - start
    logger.info(f"\nAll experiments done in {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
