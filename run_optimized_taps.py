#!/usr/bin/env python3
"""
Optimized TAPS-VLM experiment.

Key insight from analysis: PyramidDrop's success comes from late single-stage pruning at L24
(its schedule degenerates at typical keep ratios). TAPS-fixed's two-stage L18/L26 actually
hurts compared to single L24 by ~0.4%.

This script tests optimized TAPS configurations:
1. taps_l24: Single prune at L24 + TCP + context distill (match PyramidDrop's layer)
2. taps_l22: Single prune at L22 + TCP + context distill (slightly earlier)
3. taps_l26: Single prune at L26 + TCP + context distill (slightly later)
4. taps_l24_nocd: L24 + TCP, no context distill (ablation)
5. taps_l24_budget: L24 + TCP with budget constraint

If TCP and context distill genuinely help, taps_l24 should beat PyramidDrop at matched tokens.
"""

import os, sys, json, torch, gc
import numpy as np
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_multi_ratio import (
    load_benchmark, check_answer, max_tokens_for_benchmark,
)


# ============================================================================
# Optimized schedule generators
# ============================================================================

def taps_single_l24_schedule(kr, nv=576):
    """TAPS single-stage at L24 (same position as degenerate PyramidDrop)."""
    return {24: max(1, int(nv * kr))}

def taps_single_l22_schedule(kr, nv=576):
    """TAPS single-stage at L22."""
    return {22: max(1, int(nv * kr))}

def taps_single_l26_schedule(kr, nv=576):
    """TAPS single-stage at L26."""
    return {26: max(1, int(nv * kr))}

def taps_l24_adaptive(prompt, nv=576, budget_ratio=None):
    """TAPS adaptive at L24 with TCP."""
    c = keyword_predict_complexity(prompt)
    return complexity_to_schedule(c, nv, pruning_layers=[24], budget_ratio=budget_ratio)

# For comparison
def pyramiddrop_schedule(kr, nv=576):
    """PyramidDrop: progressive at layers [8, 16, 24] (degenerates at high kr)."""
    final = max(1, int(nv * kr))
    l24 = final
    l16 = min(nv, max(l24, int(l24 * 2)))
    l8 = min(nv, max(l16, int(l16 * 2)))
    return {8: l8, 16: l16, 24: l24}

def taps_original_schedule(kr, nv=576):
    """Original TAPS: two-stage at L18/L26."""
    final = max(1, int(nv * kr))
    stage1 = min(nv, max(final, int(nv * (kr + (1 - kr) * 0.6))))
    return {18: stage1, 26: final}


@torch.no_grad()
def generate_optimized(model, image, prompt, schedule, max_new_tokens=128,
                       use_context_distill=True, use_accumulated=False,
                       importance_sample_layers=None):
    """Generate with explicit control over TAPS features."""
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": num_visual}

    inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
    pruning_layers = sorted(schedule.keys())

    # For optimized TAPS: no intermediate sampling (faster), context distill controllable
    if importance_sample_layers is None:
        importance_sample_layers = list(pruning_layers)  # Only sample at pruning layers

    pruner = ProgressivePruner(
        pruning_layers=pruning_layers,
        tcp_module=None,
        enable_selective_merge=False,
        importance_sample_layers=importance_sample_layers,
        use_context_distill=use_context_distill,
        use_accumulated_importance=use_accumulated,
    )

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=inputs_embeds.device, dtype=torch.long,
    )

    past_key_values, hidden_states, position_ids, stats = pruner.prefill(
        model.model, inputs_embeds, v_start, v_end, schedule,
        attention_mask=attention_mask, vit_importance=vit_importance if use_accumulated else None,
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


def run_method(model, benchmarks, method_name, schedule_fn, kr,
               use_context_distill=True, use_accumulated=False,
               importance_sample_layers=None, is_adaptive=False,
               budget_ratio=None):
    """Run a single method/ratio combination."""
    method_results = {}

    for bench_name, samples in benchmarks.items():
        correct = 0
        total = 0
        token_counts = []
        max_tok = max_tokens_for_benchmark(bench_name)

        for s in tqdm(samples, desc=f"  {method_name}/{bench_name}"):
            if is_adaptive:
                schedule = schedule_fn(s["question"], 576, budget_ratio=budget_ratio or kr)
            else:
                schedule = schedule_fn(kr, 576)

            try:
                result = generate_optimized(
                    model, s["image"], s["question"],
                    schedule=schedule, max_new_tokens=max_tok,
                    use_context_distill=use_context_distill,
                    use_accumulated=use_accumulated,
                    importance_sample_layers=importance_sample_layers,
                )
                if check_answer(result["answer"], s["answer"], bench_name):
                    correct += 1
                total += 1
                token_counts.append(result["kept_tokens"])
            except Exception as e:
                total += 1
                if total <= 3:
                    logger.error(f"    Error: {e}")

        acc = correct / max(1, total) * 100
        avg_tok = np.mean(token_counts) if token_counts else 576
        method_results[bench_name] = {
            "accuracy": acc, "avg_tokens": float(avg_tok),
            "total": total, "correct": correct,
        }
        logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

    accs = [method_results[b]["accuracy"] for b in benchmarks if b in method_results]
    avg_tok = np.mean([method_results[b]["avg_tokens"] for b in benchmarks if b in method_results])
    return {
        "avg_accuracy": float(np.mean(accs)),
        "avg_tokens": float(avg_tok),
        "benchmarks": method_results,
    }


def main():
    logger.info("=" * 60)
    logger.info("TAPS-VLM Optimized Configuration Experiment")
    logger.info("=" * 60)

    output_dir = "experiments/optimized_taps"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "optimized_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    logger.info("Loading model...")
    model = LLaVATAPSModel("./models/llava-hf/llava-1.5-7b-hf")

    logger.info("Loading datasets...")
    benchmarks = {}
    for bench in ["pope", "textvqa", "mmbench"]:
        benchmarks[bench] = load_benchmark(bench, max_samples=0)

    kr = 0.50  # Primary comparison ratio

    # Configuration matrix
    configs = [
        # (key, description, schedule_fn, use_cd, use_acc, sample_layers, is_adaptive, budget_ratio)
        ("pyramiddrop_ref@0.50", "PyramidDrop reference (L8/16/24 degenerate)",
         pyramiddrop_schedule, False, False, None, False, None),
        ("taps_original@0.50", "Original TAPS two-stage (L18/26)",
         taps_original_schedule, True, True, [4, 8, 12, 16, 20, 24], False, None),
        ("taps_l24@0.50", "TAPS single L24 + context distill",
         taps_single_l24_schedule, True, False, None, False, None),
        ("taps_l22@0.50", "TAPS single L22 + context distill",
         taps_single_l22_schedule, True, False, None, False, None),
        ("taps_l26@0.50", "TAPS single L26 + context distill",
         taps_single_l26_schedule, True, False, None, False, None),
        ("taps_l24_nocd@0.50", "TAPS single L24 without context distill",
         taps_single_l24_schedule, False, False, None, False, None),
        ("taps_l24_adaptive@0.50", "TAPS L24 adaptive with TCP budget",
         taps_l24_adaptive, True, False, None, True, kr),
    ]

    for key, desc, sched_fn, use_cd, use_acc, slayers, is_adp, br in configs:
        if key in all_results:
            logger.info(f"  Skipping {key} (already computed)")
            continue

        logger.info(f"\n--- {key}: {desc} ---")
        result = run_method(
            model, benchmarks, key, sched_fn, kr,
            use_context_distill=use_cd, use_accumulated=use_acc,
            importance_sample_layers=slayers, is_adaptive=is_adp,
            budget_ratio=br,
        )
        all_results[key] = {"description": desc, **result}

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        gc.collect()
        torch.cuda.empty_cache()

    # Also test at 35% and 65% for the best config
    for extra_kr in [0.35, 0.65]:
        for label, sched_fn, use_cd in [
            ("taps_l24", taps_single_l24_schedule, True),
            ("taps_l24_adaptive", taps_l24_adaptive, True),
        ]:
            is_adp = "adaptive" in label
            key = f"{label}@{extra_kr:.2f}"
            if key in all_results:
                logger.info(f"  Skipping {key} (already computed)")
                continue

            logger.info(f"\n--- {key} ---")
            result = run_method(
                model, benchmarks, key, sched_fn, extra_kr,
                use_context_distill=use_cd, use_accumulated=False,
                is_adaptive=is_adp, budget_ratio=extra_kr if is_adp else None,
            )
            all_results[key] = result

            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)

            gc.collect()
            torch.cuda.empty_cache()

    # Print summary
    print("\n" + "=" * 90)
    print("OPTIMIZED TAPS CONFIGURATION RESULTS")
    print("=" * 90)
    print(f"\n{'Config':<30} {'POPE':>8} {'TextVQA':>8} {'MMBench':>8} {'Avg':>8} {'Tokens':>7}")
    print("-" * 80)

    for key in sorted(all_results.keys()):
        d = all_results[key]
        b = d.get("benchmarks", {})
        pope = b.get("pope", {}).get("accuracy", 0)
        tvqa = b.get("textvqa", {}).get("accuracy", 0)
        mmb = b.get("mmbench", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", 0)
        tok = d.get("avg_tokens", 576)
        print(f"  {key:<28} {pope:>7.1f}% {tvqa:>7.1f}% {mmb:>7.1f}% {avg:>7.1f}% {tok:>6.0f}")

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
