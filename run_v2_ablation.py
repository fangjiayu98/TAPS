"""
Ablation study for TAPS-VLM v2 (Progressive KV-Cache Pruning).

Tests 5 component ablations on 200 POPE + 200 TextVQA:
1. Full TAPS-VLM v2 (all components)
2. No ViT importance prior (LLM attention only)
3. No context distillation (pure pruning)
4. No accumulated importance (single-layer importance at pruning layer)
5. Single-stage pruning (L24 only, no L16)
6. Fixed complexity (no task-adaptive, use c=0.6)
7. Baseline (no pruning)

Also runs compression sweep at 7 fixed complexity levels.
"""
import os, sys, json, torch, time
import numpy as np
from tqdm import tqdm
from PIL import Image
from collections import OrderedDict
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner, complexity_to_schedule,
    compute_importance_from_attention, keyword_predict_complexity,
)
from datasets import load_dataset

MODEL_PATH = "./models/llava-hf/llava-1.5-7b-hf"
DATA_DIR = "./data"
OUTPUT_DIR = "./experiments/v2_ablation"
N_SAMPLES = 200


# ── Dataset loading ─────────────────────────────────────────────

def load_pope(data_dir, n):
    ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
    return [{"question": item["question"], "answer": item["answer"], "image": item["image"]}
            for item in ds["test"]][:n]

def load_textvqa(data_dir, n):
    ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
    return [{"question": item["question"], "answer": item["answers"], "image": item["image"]}
            for item in ds["validation"]][:n]


def eval_pope(pred, gt):
    p = pred.strip().lower()
    g = str(gt).strip().lower()
    if g == "yes": return 1.0 if "yes" in p else 0.0
    return 1.0 if "no" in p else 0.0

def eval_textvqa(pred, answers):
    p = pred.strip().lower()
    ans = [str(a).strip().lower() for a in answers] if isinstance(answers, list) else [str(answers).strip().lower()]
    return 1.0 if any(a in p or p in a for a in ans) else 0.0


# ── Ablation runner ─────────────────────────────────────────────

def run_ablation_config(model_obj, samples, benchmark, config_fn, name, max_tokens=10):
    """Run one ablation config on one benchmark.
    config_fn(model_obj, image, question) -> answer, kept_tokens
    """
    correct, total = 0.0, 0
    token_counts = []

    for item in tqdm(samples, desc=f"{name}/{benchmark}", ncols=80, leave=False):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image):
                continue
            image = image.convert("RGB")
            answer, kept = config_fn(model_obj, image, item["question"], max_tokens)
            token_counts.append(kept)
            if benchmark == "pope":
                correct += eval_pope(answer, item["answer"])
            else:
                correct += eval_textvqa(answer, item["answer"])
            total += 1
        except Exception as e:
            continue

    acc = correct / max(total, 1) * 100
    avg_tok = np.mean(token_counts) if token_counts else 576
    return {"accuracy": acc, "avg_tokens": float(avg_tok), "n": total}


# ── Config functions ────────────────────────────────────────────

def make_baseline_fn():
    def fn(model_obj, image, question, max_tokens):
        answer = model_obj.generate_baseline(image, question, max_new_tokens=max_tokens)
        return answer, 576
    return fn


def make_full_taps_fn():
    """Full TAPS-VLM v2 with all components."""
    def fn(model_obj, image, question, max_tokens):
        result = model_obj.generate_with_compression(
            image, question, max_new_tokens=max_tokens, use_progressive=True)
        return result["answer"], result.get("kept_tokens", 576)
    return fn


def make_no_vit_prior_fn():
    """Without ViT CLS-to-patch attention prior."""
    def fn(model_obj, image, question, max_tokens):
        inputs = model_obj._prepare_inputs(image, question)
        v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
        # Get embeddings WITHOUT vit_importance
        inputs_embeds = model_obj._get_inputs_embeds(inputs, return_vit_importance=False)
        complexity = model_obj.pruner.predict_complexity(question, None)
        schedule = complexity_to_schedule(complexity, nv)
        attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1],
                               device=model_obj.device, dtype=torch.long)
        # Prefill without ViT prior
        pkv, hs, pids, stats = model_obj.pruner.prefill(
            model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask,
            vit_importance=None)  # No ViT prior
        eos = model_obj.processor.tokenizer.eos_token_id or 2
        gen = model_obj.pruner.generate(model_obj.model, pkv, hs, pids,
                                         max_new_tokens=max_tokens, eos_token_id=eos)
        answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return answer, schedule[max(schedule.keys())]
    return fn


def make_no_context_distill_fn():
    """Without context distillation (pruned tokens' info is lost)."""
    def fn(model_obj, image, question, max_tokens):
        inputs = model_obj._prepare_inputs(image, question)
        v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
        inputs_embeds, vit_imp = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)
        complexity = model_obj.pruner.predict_complexity(question, None)
        schedule = complexity_to_schedule(complexity, nv)
        attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1],
                               device=model_obj.device, dtype=torch.long)
        # Create pruner with context distillation disabled
        pruner = ProgressivePruner(
            pruning_layers=sorted(schedule.keys()),
            tcp_module=model_obj.pruner.tcp_module,
            importance_momentum=model_obj.pruner.importance_momentum,
            importance_sample_layers=model_obj.pruner.importance_sample_layers,
        )
        # Monkey-patch to skip distillation
        pruner._context_distill = lambda hs, imp, ki, vs, ve, **kw: hs
        pkv, hs, pids, stats = pruner.prefill(
            model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask,
            vit_importance=vit_imp)
        eos = model_obj.processor.tokenizer.eos_token_id or 2
        gen = pruner.generate(model_obj.model, pkv, hs, pids,
                               max_new_tokens=max_tokens, eos_token_id=eos)
        answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return answer, schedule[max(schedule.keys())]
    return fn


def make_no_accumulated_importance_fn():
    """Without accumulated importance — use only pruning-layer attention."""
    def fn(model_obj, image, question, max_tokens):
        inputs = model_obj._prepare_inputs(image, question)
        v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
        inputs_embeds, vit_imp = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)
        complexity = model_obj.pruner.predict_complexity(question, None)
        schedule = complexity_to_schedule(complexity, nv)
        attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1],
                               device=model_obj.device, dtype=torch.long)
        # Create pruner with NO intermediate sampling layers
        pruner = ProgressivePruner(
            pruning_layers=sorted(schedule.keys()),
            tcp_module=model_obj.pruner.tcp_module,
            importance_momentum=0.0,  # No accumulation
            importance_sample_layers=[],  # No intermediate sampling
        )
        pkv, hs, pids, stats = pruner.prefill(
            model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask,
            vit_importance=None)  # Also no ViT prior for pure single-layer
        eos = model_obj.processor.tokenizer.eos_token_id or 2
        gen = pruner.generate(model_obj.model, pkv, hs, pids,
                               max_new_tokens=max_tokens, eos_token_id=eos)
        answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return answer, schedule[max(schedule.keys())]
    return fn


def make_single_stage_fn():
    """Single-stage pruning at L24 only (no L16 light trim)."""
    def fn(model_obj, image, question, max_tokens):
        inputs = model_obj._prepare_inputs(image, question)
        v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
        inputs_embeds, vit_imp = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)
        complexity = model_obj.pruner.predict_complexity(question, None)
        # Only L24, same final target
        full_schedule = complexity_to_schedule(complexity, nv)
        schedule = {24: full_schedule[24]}  # Remove L16
        attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1],
                               device=model_obj.device, dtype=torch.long)
        pruner = ProgressivePruner(
            pruning_layers=[24],
            tcp_module=model_obj.pruner.tcp_module,
            importance_momentum=model_obj.pruner.importance_momentum,
            importance_sample_layers=model_obj.pruner.importance_sample_layers,
        )
        pkv, hs, pids, stats = pruner.prefill(
            model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask,
            vit_importance=vit_imp)
        eos = model_obj.processor.tokenizer.eos_token_id or 2
        gen = pruner.generate(model_obj.model, pkv, hs, pids,
                               max_new_tokens=max_tokens, eos_token_id=eos)
        answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return answer, schedule[24]
    return fn


def make_fixed_complexity_fn(fixed_c=0.6):
    """Fixed complexity (no task-adaptive)."""
    def fn(model_obj, image, question, max_tokens):
        inputs = model_obj._prepare_inputs(image, question)
        v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
        inputs_embeds, vit_imp = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)
        schedule = complexity_to_schedule(fixed_c, nv)  # Fixed, not adaptive
        attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1],
                               device=model_obj.device, dtype=torch.long)
        pruner = ProgressivePruner(
            pruning_layers=sorted(schedule.keys()),
            tcp_module=model_obj.pruner.tcp_module,
            importance_momentum=model_obj.pruner.importance_momentum,
            importance_sample_layers=model_obj.pruner.importance_sample_layers,
        )
        pkv, hs, pids, stats = pruner.prefill(
            model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask,
            vit_importance=vit_imp)
        eos = model_obj.processor.tokenizer.eos_token_id or 2
        gen = pruner.generate(model_obj.model, pkv, hs, pids,
                               max_new_tokens=max_tokens, eos_token_id=eos)
        answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return answer, schedule[max(schedule.keys())]
    return fn


# ── Compression sweep ───────────────────────────────────────────

def run_compression_sweep(model_obj, pope_samples, textvqa_samples):
    """Sweep compression levels by fixing complexity from 0.0 to 1.0."""
    sweep_points = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    results = {}

    for c in sweep_points:
        schedule = complexity_to_schedule(c, 576)
        final_tok = schedule[max(schedule.keys())]
        name = f"c={c:.1f}_tok={final_tok}"
        print(f"\n  Sweep: complexity={c:.1f}, target_tokens={final_tok}")

        fn = make_fixed_complexity_fn(c)
        pope_r = run_ablation_config(model_obj, pope_samples, "pope", fn, name, max_tokens=10)
        tvqa_r = run_ablation_config(model_obj, textvqa_samples, "textvqa", fn, name, max_tokens=20)

        results[name] = {
            "complexity": c,
            "target_tokens": final_tok,
            "pope": pope_r,
            "textvqa": tvqa_r,
        }
        print(f"    POPE={pope_r['accuracy']:.1f}% TextVQA={tvqa_r['accuracy']:.1f}% "
              f"Tokens(P/T)={pope_r['avg_tokens']:.0f}/{tvqa_r['avg_tokens']:.0f}")

    return results


# ── Main ────────────────────────────────────────────────────────

ABLATION_CONFIGS = OrderedDict([
    ("baseline",              make_baseline_fn),
    ("full_taps_v2",          make_full_taps_fn),
    ("no_vit_prior",          make_no_vit_prior_fn),
    ("no_context_distill",    make_no_context_distill_fn),
    ("no_accumulated_imp",    make_no_accumulated_importance_fn),
    ("single_stage_L24",      make_single_stage_fn),
    ("fixed_complexity_0.6",  lambda: make_fixed_complexity_fn(0.6)),
])


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 80)
    print("TAPS-VLM v2 Ablation Study")
    print(f"  {len(ABLATION_CONFIGS)} configs × (200 POPE + 200 TextVQA)")
    print("=" * 80)

    model_obj = LLaVATAPSModel(model_path=MODEL_PATH, method="taps_vlm")
    pope_samples = load_pope(DATA_DIR, N_SAMPLES)
    tvqa_samples = load_textvqa(DATA_DIR, N_SAMPLES)
    print(f"Loaded {len(pope_samples)} POPE, {len(tvqa_samples)} TextVQA samples")

    # ── Part 1: Component ablation ──
    print("\n" + "=" * 80)
    print("Part 1: Component Ablation")
    print("=" * 80)

    all_results = {}
    for name, fn_maker in ABLATION_CONFIGS.items():
        print(f"\n--- {name} ---")
        config_fn = fn_maker()
        pope_r = run_ablation_config(model_obj, pope_samples, "pope", config_fn, name, max_tokens=10)
        tvqa_r = run_ablation_config(model_obj, tvqa_samples, "textvqa", config_fn, name, max_tokens=20)
        all_results[name] = {"pope": pope_r, "textvqa": tvqa_r}
        print(f"  POPE={pope_r['accuracy']:.1f}% ({pope_r['avg_tokens']:.0f} tok) | "
              f"TextVQA={tvqa_r['accuracy']:.1f}% ({tvqa_r['avg_tokens']:.0f} tok)")

    # ── Part 2: Compression sweep ──
    print("\n" + "=" * 80)
    print("Part 2: Compression Rate Sweep")
    print("=" * 80)
    sweep_results = run_compression_sweep(model_obj, pope_samples, tvqa_samples)

    # ── Save results ──
    output = {"ablation": all_results, "compression_sweep": sweep_results}
    with open(os.path.join(OUTPUT_DIR, "ablation_results.json"), "w") as f:
        json.dump(output, f, indent=2)

    # ── Print summary tables ──
    print("\n" + "=" * 90)
    print("ABLATION RESULTS SUMMARY")
    print("=" * 90)
    print(f"{'Config':<24} | {'POPE':>6} | {'TVQA':>6} | {'Avg':>5} | {'Tok(P)':>6} | {'Tok(T)':>6} | {'ΔTVQA':>6}")
    print("-" * 90)

    baseline_tvqa = all_results.get("baseline", {}).get("textvqa", {}).get("accuracy", 0)
    for name, r in all_results.items():
        pa = r["pope"]["accuracy"]
        ta = r["textvqa"]["accuracy"]
        pt = r["pope"]["avg_tokens"]
        tt = r["textvqa"]["avg_tokens"]
        dt = ta - baseline_tvqa
        print(f"{name:<24} | {pa:>5.1f}% | {ta:>5.1f}% | {(pa+ta)/2:>4.1f}% | {pt:>5.0f} | {tt:>5.0f} | {dt:>+5.1f}%")

    print("\n" + "=" * 90)
    print("COMPRESSION SWEEP")
    print("=" * 90)
    print(f"{'Complexity':>10} | {'Tokens':>6} | {'POPE':>6} | {'TVQA':>6} | {'Avg':>5}")
    print("-" * 50)
    for name, r in sweep_results.items():
        pa = r["pope"]["accuracy"]
        ta = r["textvqa"]["accuracy"]
        print(f"{r['complexity']:>10.1f} | {r['target_tokens']:>6} | {pa:>5.1f}% | {ta:>5.1f}% | {(pa+ta)/2:>4.1f}%")

    print(f"\nResults saved to {OUTPUT_DIR}/ablation_results.json")
