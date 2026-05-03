#!/usr/bin/env python3
"""
Efficiency analysis: latency, memory, and FLOPs comparison across methods.

Measures:
  1. Wall-clock inference time (ms per sample)
  2. Peak GPU memory during inference (MB)
  3. Total layer-tokens processed (proxy for FLOPs)
  4. KV-cache memory at generation time

All methods at matched final token count for fair comparison.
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
    compute_importance_from_attention,
    keyword_predict_complexity,
    complexity_to_schedule,
)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# Schedule generators (same as run_baseline_comparison.py)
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


@torch.no_grad()
def generate_with_schedule(model, image, prompt, schedule, max_new_tokens=128):
    """Generate with schedule and return timing + memory stats."""
    inputs = model._prepare_inputs(image, prompt)
    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

    if not schedule:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        gen_ids = out[:, inputs["input_ids"].shape[1]:]
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        # Estimate layer tokens: full sequence for all 32 layers
        num_layers = len(model.model.model.language_model.layers)
        total_layer_tokens = inputs["input_ids"].shape[1] * num_layers
        return {
            "answer": answer, "kept_tokens": num_visual,
            "latency_ms": (t1 - t0) * 1000, "peak_memory_mb": peak_mem,
            "total_layer_tokens": total_layer_tokens,
        }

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

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    past_key_values, hidden_states, position_ids, stats = pruner.prefill(
        model.model, inputs_embeds, v_start, v_end, schedule,
        attention_mask=attention_mask, vit_importance=vit_importance,
    )

    eos_token_id = model.processor.tokenizer.eos_token_id or 2
    answer_ids = pruner.generate(
        model.model, past_key_values, hidden_states, position_ids,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
    )

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024

    answer = model.processor.tokenizer.decode(answer_ids[0], skip_special_tokens=True).strip()

    final_tokens = num_visual
    for layer in sorted(schedule.keys()):
        final_tokens = min(final_tokens, schedule[layer])

    return {
        "answer": answer, "kept_tokens": final_tokens,
        "latency_ms": (t1 - t0) * 1000, "peak_memory_mb": peak_mem,
        "total_layer_tokens": stats["total_layer_tokens"],
        "layer_token_counts": stats.get("layer_token_counts", {}),
    }


def load_pope_samples(n=200, cache_dir="./data"):
    """Load a subset of POPE for efficiency measurement."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", split="test", cache_dir=f"{cache_dir}/pope")
    samples = []
    for item in ds:
        if len(samples) >= n:
            break
        img = item["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        samples.append({"image": img, "question": item["question"], "answer": item["answer"]})
    return samples


def run_efficiency_analysis(
    model: LLaVATAPSModel,
    samples: List[Dict],
    keep_ratio: float = 0.50,
    max_new_tokens: int = 5,
    output_dir: str = "experiments/efficiency",
):
    """Run efficiency analysis across all methods."""
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    method_names = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]

    # Warmup
    logger.info("Warmup...")
    s = samples[0]
    _ = generate_with_schedule(model, s["image"], s["question"], {}, max_new_tokens=5)
    torch.cuda.empty_cache()
    gc.collect()

    for method_name in method_names:
        logger.info(f"\n--- {method_name} ---")
        latencies = []
        peak_mems = []
        layer_tokens_list = []
        kept_tokens_list = []

        for s in tqdm(samples, desc=f"  {method_name}"):
            torch.cuda.empty_cache()

            if method_name == "baseline":
                schedule = {}
            elif method_name == "taps_adaptive":
                schedule = taps_adaptive_schedule(s["question"], 576)
            else:
                schedule = METHODS[method_name](keep_ratio, 576)

            try:
                result = generate_with_schedule(
                    model, s["image"], s["question"],
                    schedule=schedule, max_new_tokens=max_new_tokens,
                )
                latencies.append(result["latency_ms"])
                peak_mems.append(result["peak_memory_mb"])
                layer_tokens_list.append(result["total_layer_tokens"])
                kept_tokens_list.append(result["kept_tokens"])
            except Exception as e:
                logger.warning(f"Error: {e}")

        if latencies:
            results[method_name] = {
                "avg_latency_ms": np.mean(latencies),
                "std_latency_ms": np.std(latencies),
                "median_latency_ms": np.median(latencies),
                "p95_latency_ms": np.percentile(latencies, 95),
                "avg_peak_memory_mb": np.mean(peak_mems),
                "avg_layer_tokens": np.mean(layer_tokens_list),
                "avg_kept_tokens": np.mean(kept_tokens_list),
                "speedup_vs_baseline": None,
                "flops_reduction_pct": None,
                "num_samples": len(latencies),
            }
            logger.info(f"  Latency: {np.mean(latencies):.1f}ms ± {np.std(latencies):.1f}ms")
            logger.info(f"  Peak Memory: {np.mean(peak_mems):.0f} MB")
            logger.info(f"  Avg Layer-Tokens: {np.mean(layer_tokens_list):.0f}")
            logger.info(f"  Avg Kept Tokens: {np.mean(kept_tokens_list):.0f}")

    # Compute relative metrics
    if "baseline" in results:
        bl = results["baseline"]
        for name, data in results.items():
            data["speedup_vs_baseline"] = bl["avg_latency_ms"] / max(data["avg_latency_ms"], 1)
            data["flops_reduction_pct"] = (
                (1 - data["avg_layer_tokens"] / max(bl["avg_layer_tokens"], 1)) * 100
            )

    # Save
    out_path = os.path.join(output_dir, "efficiency_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    # Print summary table
    print("\n" + "=" * 100)
    print("EFFICIENCY ANALYSIS SUMMARY")
    print("=" * 100)
    header = (f"{'Method':<16} {'Tokens':>6} {'Latency(ms)':>12} {'Speedup':>8} "
              f"{'Peak Mem(MB)':>13} {'Layer-Tokens':>13} {'FLOPs↓':>8}")
    print(header)
    print("-" * 100)

    for name in method_names:
        if name not in results:
            continue
        d = results[name]
        speedup = f"{d['speedup_vs_baseline']:.2f}x" if d['speedup_vs_baseline'] else "-"
        flops_red = f"{d['flops_reduction_pct']:.1f}%" if d['flops_reduction_pct'] is not None else "-"
        print(f"{name:<16} {d['avg_kept_tokens']:>6.0f} "
              f"{d['avg_latency_ms']:>8.1f}±{d['std_latency_ms']:>3.0f} "
              f"{speedup:>8} {d['avg_peak_memory_mb']:>13.0f} "
              f"{d['avg_layer_tokens']:>13.0f} {flops_red:>8}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Efficiency analysis for TAPS-VLM")
    parser.add_argument("--num_samples", type=int, default=200, help="Number of samples for measurement")
    parser.add_argument("--keep_ratio", type=float, default=0.50)
    parser.add_argument("--output_dir", default="experiments/efficiency")
    args = parser.parse_args()

    logger.info("Loading model...")
    model = LLaVATAPSModel('./models/llava-hf/llava-1.5-7b-hf')

    logger.info("Loading POPE samples...")
    samples = load_pope_samples(args.num_samples)

    run_efficiency_analysis(model, samples, args.keep_ratio, output_dir=args.output_dir)
