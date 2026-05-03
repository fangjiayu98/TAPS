#!/usr/bin/env python3
"""
Layer Position Ablation — The paper's strongest argument.

Tests pruning at different layer positions (2/4/8/12/16/18/22/26) with the
SAME compression ratio (keep=288 tokens, ~50%) and SAME importance scoring
(vanilla attention only, no TAPS-specific features).

This isolates the effect of WHERE pruning happens, independent of HOW
importance is computed. Expected result: accuracy monotonically increases
from layer 2 to ~18, proving that late pruning is the core contribution.

Usage:
  python run_layer_position_ablation.py
  python run_layer_position_ablation.py --benchmarks pope textvqa --max_samples 1000
  python run_layer_position_ablation.py --layers 2 8 18 26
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
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    generate_with_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# Layer position configurations
# ============================================================================

# All configurations keep exactly 288 tokens (50% of 576)
# All use vanilla attention importance only (no TAPS features)
KEEP_TOKENS = 288
NUM_VISUAL = 576

LAYER_POSITIONS = [2, 4, 8, 12, 16, 18, 22, 26]


def make_single_layer_schedule(layer, keep=KEEP_TOKENS):
    """Single-shot pruning at a specific layer."""
    return {layer: keep}


# ============================================================================
# Generate with vanilla importance (no TAPS features)
# ============================================================================

@torch.no_grad()
def generate_vanilla_prune(model, image, prompt, schedule, max_new_tokens=128):
    """Generate with pruning using ONLY vanilla attention importance.

    No context distillation, no accumulated importance, no ViT prior.
    This ensures a fair comparison of layer positions.
    """
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    inputs_embeds = model._get_inputs_embeds(inputs, return_vit_importance=False)
    pruning_layers = sorted(schedule.keys())

    # Vanilla pruner: no context distillation, no accumulated importance
    # Only sample importance at the pruning layers themselves
    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=pruning_layers,  # Only at pruning point
        use_context_distill=False,
        use_accumulated_importance=False,
    )

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=inputs_embeds.device, dtype=torch.long,
    )

    past_key_values, hidden_states, position_ids, stats = pruner.prefill(
        model.model, inputs_embeds, v_start, v_end, schedule,
        attention_mask=attention_mask,
        vit_importance=None,  # No ViT prior
    )

    eos_token_id = model.processor.tokenizer.eos_token_id or 2
    answer_ids = pruner.generate(
        model.model, past_key_values, hidden_states, position_ids,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
    )

    answer = model.processor.tokenizer.decode(answer_ids[0], skip_special_tokens=True).strip()
    final_tokens = min(schedule.values())

    return {"answer": answer, "kept_tokens": final_tokens}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Layer position ablation for TAPS-VLM")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench", "gqa"])
    parser.add_argument("--max_samples", type=int, default=0, help="0 for full dataset")
    parser.add_argument("--layers", nargs="+", type=int, default=LAYER_POSITIONS)
    parser.add_argument("--keep_tokens", type=int, default=KEEP_TOKENS)
    parser.add_argument("--output_dir", default="experiments/a_conference_supplement/layer_position_ablation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "layer_position_results.json")

    # Load existing results
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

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

    # Run baseline first
    baseline_key = "baseline"
    if baseline_key not in all_results:
        logger.info("\n=== Running Baseline (no compression, 576 tokens) ===")
        baseline_results = {}
        for bench, samples in benchmark_data.items():
            correct = 0
            total = 0
            max_tok = max_tokens_for_benchmark(bench)
            for s in tqdm(samples, desc=f"baseline/{bench}", leave=False):
                try:
                    result = generate_vanilla_prune(
                        model, s["image"], s["question"],
                        schedule={}, max_new_tokens=max_tok,
                    )
                    if check_answer(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                except Exception as e:
                    total += 1
            acc = correct / max(1, total) * 100
            baseline_results[bench] = {"accuracy": acc, "total": total, "correct": correct,
                                        "avg_tokens": NUM_VISUAL}
            logger.info(f"  {bench}: {acc:.2f}% ({correct}/{total})")

        all_results[baseline_key] = {
            "layer": "none", "keep_tokens": NUM_VISUAL,
            "benchmarks": baseline_results,
        }
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect(); torch.cuda.empty_cache()

    # Run each layer position
    for layer in args.layers:
        key = f"layer_{layer}"
        if key in all_results:
            logger.info(f"Skipping layer {layer} (already done)")
            continue

        schedule = make_single_layer_schedule(layer, args.keep_tokens)
        logger.info(f"\n=== Layer {layer}: schedule={schedule} ({args.keep_tokens} tokens) ===")

        layer_results = {}
        for bench, samples in benchmark_data.items():
            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench)

            for s in tqdm(samples, desc=f"layer{layer}/{bench}", leave=False):
                try:
                    result = generate_vanilla_prune(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                    )
                    if check_answer(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = np.mean(token_counts) if token_counts else args.keep_tokens
            layer_results[bench] = {"accuracy": acc, "total": total, "correct": correct,
                                     "avg_tokens": float(avg_tok)}
            logger.info(f"  {bench}: {acc:.2f}% ({correct}/{total}), tokens: {avg_tok:.0f}")

        all_results[key] = {
            "layer": layer, "keep_tokens": args.keep_tokens,
            "benchmarks": layer_results,
        }

        # Save incrementally
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect(); torch.cuda.empty_cache()

    # Print summary table
    print("\n" + "=" * 110)
    print(f"LAYER POSITION ABLATION (keep={args.keep_tokens} tokens, vanilla attention)")
    print("=" * 110)

    benchmarks_list = list(benchmark_data.keys())
    header = f"{'Prune Layer':<14} {'Tokens':>6}"
    for b in benchmarks_list:
        header += f" {b:>10}"
    header += f" {'Avg':>10}"
    print(header)
    print("-" * 110)

    # Baseline
    if baseline_key in all_results:
        bd = all_results[baseline_key]["benchmarks"]
        accs = [bd[b]["accuracy"] for b in benchmarks_list if b in bd]
        row = f"{'Baseline':<14} {NUM_VISUAL:>6}"
        for b in benchmarks_list:
            if b in bd:
                row += f" {bd[b]['accuracy']:>9.2f}%"
            else:
                row += f" {'N/A':>10}"
        row += f" {np.mean(accs):>9.2f}%"
        print(row)

    print("-" * 110)

    for layer in sorted(args.layers):
        key = f"layer_{layer}"
        if key not in all_results:
            continue
        bd = all_results[key]["benchmarks"]
        accs = [bd[b]["accuracy"] for b in benchmarks_list if b in bd]
        row = f"{'Layer ' + str(layer):<14} {args.keep_tokens:>6}"
        for b in benchmarks_list:
            if b in bd:
                row += f" {bd[b]['accuracy']:>9.2f}%"
            else:
                row += f" {'N/A':>10}"
        row += f" {np.mean(accs):>9.2f}%"
        print(row)

    print(f"\nResults saved to {output_path}")
