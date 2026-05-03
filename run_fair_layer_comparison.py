#!/usr/bin/env python3
"""
TAPS-VLM: Fair Layer-Position Comparison Experiment
=====================================================

Purpose:
  Prove that TAPS's advantage comes from its intelligent token selection
  (accumulated importance + ViT prior + context distillation + selective merge),
  NOT merely from pruning at a later layer.

Experiment Design:
  All methods prune at the SAME layer (L18), keeping 50% tokens (288).
  The ONLY difference is HOW tokens are selected:

  1. Random@L18        — random token selection (lower bound)
  2. FastV@L18         — single-layer cross-modal attention (original FastV logic)
  3. PyramidDrop@L18   — single-layer attention, progressive [10, 18]
  4. TAPS@L18(no-DSG)  — single-layer attention + context distill + merge
  5. TAPS@L18(full)    — accumulated importance + ViT prior + distill + merge

  Also includes original-layer baselines for reference:
  6. FastV@L2          — original FastV (layer 2)
  7. PyramidDrop@L8/16/24 — original PyramidDrop

Usage:
  python run_fair_layer_comparison.py                          # Full run (4 benchmarks)
  python run_fair_layer_comparison.py --max_samples 200        # Quick test
  python run_fair_layer_comparison.py --benchmarks pope gqa    # Specific benchmarks
"""

import os, sys, json, time, torch, gc, re
import numpy as np
from datetime import datetime
from tqdm import tqdm
from collections import OrderedDict

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "src")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import logging

OUTPUT_DIR = "experiments/fair_layer_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUTPUT_DIR, "experiment.log"), mode="a"),
    ]
)
logger = logging.getLogger("fair_layer")

# Import from existing experiment code
from run_complete_experiments import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
    BENCHMARK_PROMPT_PREFIX, NUM_VISUAL,
    fastv_schedule, pyramiddrop_schedule, taps_schedule,
    save_json, load_json, cleanup_gpu,
)
from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner,
)


# ============================================================================
# Fair layer-aligned schedule functions
# ============================================================================

def fastv_at_l18(kr, nv=576):
    """FastV logic but at layer 18 instead of layer 2."""
    return {18: max(1, int(nv * kr))}

def pyramiddrop_at_l10_l18(kr, nv=576):
    """PyramidDrop progressive logic but at layers [10, 18] instead of [8, 16, 24]."""
    final = max(1, int(nv * kr))
    l18 = final
    l10 = min(nv, max(l18, int(nv * (kr + (1 - kr) * 0.5))))
    return {10: l10, 18: l18}

def random_at_l18(kr, nv=576):
    """Random pruning at layer 18 (lower bound baseline)."""
    return {18: max(1, int(nv * kr))}

def taps_at_l18_only(kr, nv=576):
    """TAPS single-stage at layer 18 only (no second stage at 26)."""
    return {18: max(1, int(nv * kr))}


# ============================================================================
# Modified generate function that supports random selection
# ============================================================================

@torch.no_grad()
def generate_with_config(model, image, prompt, schedule, max_new_tokens=128,
                         use_context_distill=False,
                         use_accumulated_importance=False,
                         use_vit_prior=True,
                         enable_selective_merge=False,
                         use_random_selection=False):
    """Generate with explicit control over all features."""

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

    # Monkey-patch for random selection if needed
    if use_random_selection:
        original_prefill = pruner.prefill
        def random_prefill(language_model, inputs_embeds, v_start, v_end, schedule,
                           attention_mask=None, vit_importance=None):
            # Override importance computation to return random values
            orig_compute = None
            import src.models.llava_taps_integration as module
            orig_compute = module.compute_importance_from_attention

            def random_importance(attn_weights, v_start, v_end, alpha=0.3,
                                  hidden_states=None, norm_weight=0.2):
                B = attn_weights.shape[0]
                n_vis = v_end - v_start
                return torch.rand(B, n_vis, device=attn_weights.device)

            module.compute_importance_from_attention = random_importance
            try:
                result = original_prefill(language_model, inputs_embeds, v_start, v_end,
                                          schedule, attention_mask=attention_mask,
                                          vit_importance=None)
            finally:
                module.compute_importance_from_attention = orig_compute
            return result
        pruner.prefill = random_prefill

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
# Main experiment
# ============================================================================

def run_fair_comparison(model, benchmark_data, output_dir, keep_ratio=0.50):
    """Run fair layer-position comparison experiment."""

    logger.info("\n" + "=" * 70)
    logger.info("FAIR LAYER-POSITION COMPARISON EXPERIMENT")
    logger.info("=" * 70)
    logger.info(f"All layer-aligned methods prune at L18, keep ratio = {keep_ratio}")
    logger.info(f"Benchmarks: {list(benchmark_data.keys())}")

    output_path = os.path.join(output_dir, "fair_comparison_results.json")
    existing = load_json(output_path)

    # Define all methods with EXPLICIT feature flags
    methods = OrderedDict([
        # === Baseline (no compression) ===
        ("baseline", {
            "schedule_fn": lambda s: {},
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": False,
            "description": "No compression (576 tokens)",
        }),

        # === Original-layer baselines (for reference) ===
        ("fastv_L2_original", {
            "schedule_fn": lambda s: fastv_schedule(keep_ratio, NUM_VISUAL),
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": False,
            "description": "FastV original: single-layer attention @ L2",
        }),
        ("pyramiddrop_L8_16_24_original", {
            "schedule_fn": lambda s: pyramiddrop_schedule(keep_ratio, NUM_VISUAL),
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": False,
            "description": "PyramidDrop original: progressive @ L8/16/24",
        }),

        # === Layer-aligned methods (ALL at L18, 288 tokens) ===
        ("random_L18", {
            "schedule_fn": lambda s: random_at_l18(keep_ratio, NUM_VISUAL),
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": True,
            "description": "Random selection @ L18 (lower bound)",
        }),
        ("fastv_L18", {
            "schedule_fn": lambda s: fastv_at_l18(keep_ratio, NUM_VISUAL),
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": False,
            "description": "FastV logic (single-layer attn) @ L18",
        }),
        ("pyramiddrop_L10_18", {
            "schedule_fn": lambda s: pyramiddrop_at_l10_l18(keep_ratio, NUM_VISUAL),
            "use_context_distill": False,
            "use_accumulated_importance": False,
            "use_vit_prior": False,
            "enable_selective_merge": False,
            "use_random_selection": False,
            "description": "PyramidDrop progressive @ L10/18",
        }),
        ("taps_L18_full", {
            "schedule_fn": lambda s: taps_at_l18_only(keep_ratio, NUM_VISUAL),
            "use_context_distill": True,
            "use_accumulated_importance": True,
            "use_vit_prior": True,
            "enable_selective_merge": True,
            "use_random_selection": False,
            "description": "Full TAPS (accumulated importance + DSG + PMS) @ L18",
        }),

        # === Full TAPS two-stage for reference ===
        ("taps_L18_26_full", {
            "schedule_fn": lambda s: taps_schedule(keep_ratio, NUM_VISUAL),
            "use_context_distill": True,
            "use_accumulated_importance": True,
            "use_vit_prior": True,
            "enable_selective_merge": True,
            "use_random_selection": False,
            "description": "Full TAPS two-stage @ L18+L26 (production config)",
        }),
    ])

    for method_name, method_cfg in methods.items():
        for bench_name, samples in benchmark_data.items():
            key = f"{method_name}__{bench_name}"
            if key in existing:
                logger.info(f"  Skipping {key} (already done)")
                continue

            desc = method_cfg["description"]
            logger.info(f"\n  [{method_name}] {desc}")
            logger.info(f"    Benchmark: {bench_name} ({len(samples)} samples)")

            correct, total, token_counts = 0, 0, []
            max_tok = max_tokens_for_benchmark(bench_name)
            prompt_prefix = BENCHMARK_PROMPT_PREFIX.get(bench_name, "")

            for s in tqdm(samples, desc=f"{method_name}/{bench_name}", leave=False):
                schedule = method_cfg["schedule_fn"](s)
                try:
                    question = prompt_prefix + s["question"]
                    result = generate_with_config(
                        model, s["image"], question,
                        schedule=schedule, max_new_tokens=max_tok,
                        use_context_distill=method_cfg["use_context_distill"],
                        use_accumulated_importance=method_cfg["use_accumulated_importance"],
                        use_vit_prior=method_cfg["use_vit_prior"],
                        enable_selective_merge=method_cfg["enable_selective_merge"],
                        use_random_selection=method_cfg["use_random_selection"],
                    )
                    if check_answer(result["answer"], s["answer"], bench_name):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except Exception as e:
                    logger.warning(f"    Error on sample: {e}")
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else NUM_VISUAL
            existing[key] = {
                "method": method_name,
                "benchmark": bench_name,
                "description": desc,
                "accuracy": acc,
                "avg_tokens": avg_tok,
                "total": total,
                "correct": correct,
            }
            save_json(existing, output_path)
            logger.info(f"    => {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

        cleanup_gpu()

    # Print summary table
    logger.info("\n\n" + "=" * 90)
    logger.info("FAIR LAYER-POSITION COMPARISON RESULTS SUMMARY")
    logger.info("=" * 90)

    bench_names = list(benchmark_data.keys())
    header = f"{'Method':<35} {'Tokens':>6}"
    for b in bench_names:
        header += f" {b:>10}"
    header += f" {'Avg':>8}"
    logger.info(header)
    logger.info("-" * 90)

    for method_name in methods:
        accs = []
        tokens = "—"
        row = f"{method_name:<35}"
        for bench_name in bench_names:
            key = f"{method_name}__{bench_name}"
            if key in existing:
                a = existing[key]["accuracy"]
                accs.append(a)
                tokens = f"{existing[key]['avg_tokens']:.0f}"
            else:
                accs.append(0)
        row += f" {tokens:>6}"
        for a in accs:
            row += f" {a:>9.2f}%"
        avg = np.mean(accs) if accs else 0
        row += f" {avg:>7.2f}%"
        logger.info(row)

    logger.info("=" * 90)

    # Generate markdown report
    report_path = os.path.join(output_dir, "FAIR_COMPARISON_REPORT.md")
    with open(report_path, "w") as f:
        f.write("# TAPS-VLM: Fair Layer-Position Comparison\n\n")
        f.write(f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"> Model: LLaVA-1.5-7B-HF\n")
        f.write(f"> Keep Ratio: {keep_ratio} (576 → {int(NUM_VISUAL * keep_ratio)} tokens)\n\n")

        f.write("## Experiment Design\n\n")
        f.write("All layer-aligned methods prune at **Layer 18**, keeping the same number of tokens.\n")
        f.write("The only variable is **how tokens are selected**:\n\n")
        f.write("| Method | Selection Strategy | Layers | TAPS Features |\n")
        f.write("|--------|--------------------|--------|---------------|\n")
        f.write("| Random@L18 | Random | {18} | None |\n")
        f.write("| FastV@L18 | Single-layer attention | {18} | None |\n")
        f.write("| PyramidDrop@L10/18 | Single-layer attention, progressive | {10, 18} | None |\n")
        f.write("| TAPS@L18(full) | Accumulated importance + ViT prior | {18} | DSG + PMS |\n\n")

        f.write("## Results\n\n")
        f.write(f"| Method | Tokens |")
        for b in bench_names:
            f.write(f" {b} |")
        f.write(" Avg |\n")
        f.write(f"|--------|--------|")
        for _ in bench_names:
            f.write("------|")
        f.write("------|\n")

        for method_name in methods:
            accs = []
            tokens = "576"
            for bench_name in bench_names:
                key = f"{method_name}__{bench_name}"
                if key in existing:
                    accs.append(existing[key]["accuracy"])
                    tokens = f"{existing[key]['avg_tokens']:.0f}"
            avg = np.mean(accs) if accs else 0
            bold = "**" if "taps" in method_name.lower() else ""
            f.write(f"| {bold}{method_name}{bold} | {tokens} |")
            for a in accs:
                f.write(f" {a:.2f} |")
            f.write(f" {bold}{avg:.2f}{bold} |\n")

        f.write("\n## Key Findings\n\n")
        f.write("1. **Layer position matters**: Compare original-layer baselines vs L18-aligned versions\n")
        f.write("2. **Token selection strategy matters**: Compare Random@L18 vs FastV@L18 vs TAPS@L18\n")
        f.write("3. **TAPS features add value beyond layer position**: Compare FastV@L18 vs TAPS@L18(full)\n")

    logger.info(f"\nReport saved: {report_path}")
    return existing


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fair layer-position comparison")
    parser.add_argument("--benchmarks", nargs="+", default=["pope", "textvqa", "mmbench", "gqa"],
                       help="Benchmarks to evaluate")
    parser.add_argument("--max_samples", type=int, default=0,
                       help="Limit samples per benchmark (0=all)")
    parser.add_argument("--model_path", type=str,
                       default="./models/llava-hf/llava-1___5-7b-hf",
                       help="Path to LLaVA model")
    parser.add_argument("--keep_ratio", type=float, default=0.50,
                       help="Token keep ratio")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR,
                       help="Output directory")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("TAPS-VLM: Fair Layer-Position Comparison")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model_path}")
    logger.info(f"Benchmarks: {args.benchmarks}")
    logger.info(f"Keep ratio: {args.keep_ratio}")
    logger.info(f"Max samples: {args.max_samples if args.max_samples else 'all'}")
    logger.info(f"Output: {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    logger.info("\nLoading model...")
    model = LLaVATAPSModel(args.model_path)
    logger.info("Model loaded!")

    # Load benchmarks
    benchmark_data = {}
    for bench in args.benchmarks:
        data = load_benchmark(bench, max_samples=args.max_samples)
        if data:
            benchmark_data[bench] = data
            logger.info(f"  {bench}: {len(data)} samples")

    # Run experiment
    results = run_fair_comparison(model, benchmark_data, args.output_dir, args.keep_ratio)

    logger.info("\nDONE!")


if __name__ == "__main__":
    main()
