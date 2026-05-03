#!/usr/bin/env python3
"""Experiments to validate adaptive TCP and high-compression CD."""

import os, sys, json, time, logging, torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.models.llava_taps_integration import (
    LLaVATAPSModel, complexity_to_schedule, keyword_predict_complexity,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_benchmarks(data_dir, benchmarks, max_samples):
    """Load benchmark datasets."""
    from datasets import load_dataset
    from PIL import Image
    datasets = {}
    for bm in benchmarks:
        logger.info(f"Loading {bm}...")
        if bm == "pope":
            ds = load_dataset("lmms-lab/POPE", split="test", cache_dir=os.path.join(data_dir, "pope"))
            samples = []
            for item in ds:
                if len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({"image": img, "question": item["question"],
                                "answer": item["answer"].strip().lower()})
            datasets[bm] = samples
        elif bm == "textvqa":
            ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir=os.path.join(data_dir, "textvqa"))
            samples = []
            for item in ds:
                if len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                answers = item.get("answers", [item.get("answer", "")])
                if isinstance(answers, str):
                    answers = [answers]
                samples.append({"image": img, "question": item["question"],
                                "answer": answers})
            datasets[bm] = samples
        elif bm == "mmbench":
            ds = load_dataset("lmms-lab/MMBench", name="en", split="dev",
                              cache_dir=os.path.join(data_dir, "mmbench"))
            samples = []
            for item in ds:
                if len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                q = item["question"]
                options = []
                for key in ["A", "B", "C", "D"]:
                    val = item.get(key, "")
                    if val:
                        options.append(f"({key}) {val}")
                if options:
                    q = q + "\n" + "\n".join(options) + "\nAnswer with the option letter."
                samples.append({"image": img, "question": q, "answer": item.get("answer", "").strip()})
            datasets[bm] = samples
        elif bm == "scienceqa":
            ds = load_dataset("derek-thomas/ScienceQA", split="test",
                              cache_dir=os.path.join(data_dir, "scienceqa"))
            samples = []
            for item in ds:
                if len(samples) >= max_samples:
                    break
                img = item.get("image")
                if img is None:
                    continue
                if img.mode != "RGB":
                    img = img.convert("RGB")
                q = item["question"]
                choices = item.get("choices", [])
                for i, c in enumerate(choices):
                    q += f"\n({chr(65+i)}) {c}"
                q += "\nAnswer with the option letter."
                ans_idx = item.get("answer", 0)
                ans = chr(65 + ans_idx) if isinstance(ans_idx, int) else str(ans_idx)
                samples.append({"image": img, "question": q, "answer": ans})
            datasets[bm] = samples
        elif bm == "mme":
            ds = load_dataset("lmms-lab/MME", split="test",
                              cache_dir=os.path.join(data_dir, "mme"))
            samples = []
            for item in ds:
                if len(samples) >= max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({"image": img, "question": item["question"],
                                "answer": item.get("answer", "").strip().lower()})
            datasets[bm] = samples
        logger.info(f"  Loaded {len(datasets[bm])} {bm} samples")
    return datasets


def _max_tokens(bm):
    return 5 if bm in ("pope", "mme") else 16 if bm in ("mmbench", "scienceqa") else 32


def check_answer(pred, gt, bm):
    pred = pred.strip().lower()
    if bm in ("pope", "mme"):
        return pred.startswith(gt.lower()) if isinstance(gt, str) else False
    elif bm == "textvqa":
        if isinstance(gt, list):
            return any(a.lower() in pred for a in gt) or pred in [a.lower() for a in gt]
        return gt.lower() in pred
    elif bm in ("mmbench", "scienceqa"):
        gt_letter = gt.strip().upper()
        pred_upper = pred.strip().upper()
        if pred_upper and pred_upper[0] == gt_letter:
            return True
        if f"({gt_letter.lower()})" in pred or f"{gt_letter.lower()})" in pred:
            return True
        return False
    return pred == str(gt).lower()


# =============================================================================
# Experiment 1: Adaptive vs Fixed Compression
# =============================================================================

def run_adaptive_vs_fixed(model, datasets, benchmarks, output_dir, max_samples):
    """Compare adaptive TCP (wide range) vs fixed compression rates."""
    logger.info("=" * 70)
    logger.info("EXPERIMENT 1: ADAPTIVE TCP vs FIXED COMPRESSION")
    logger.info("=" * 70)

    all_results = {}

    # --- A) Baseline (no compression) ---
    logger.info("\n=== Baseline ===")
    baseline = {}
    for bm in benchmarks:
        if bm not in datasets:
            continue
        correct = 0
        for sample in tqdm(datasets[bm][:max_samples], desc=f"baseline/{bm}"):
            try:
                inputs = model._prepare_inputs(sample["image"], sample["question"])
                out = model.model.generate(**inputs, max_new_tokens=_max_tokens(bm), do_sample=False)
                gen = out[:, inputs["input_ids"].shape[1]:]
                ans = model.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                if check_answer(ans, sample["answer"], bm):
                    correct += 1
            except Exception as e:
                pass
        acc = correct / len(datasets[bm][:max_samples]) * 100
        baseline[bm] = acc
        logger.info(f"  {bm}: {acc:.1f}% ({correct}/{len(datasets[bm][:max_samples])})")
    baseline["avg"] = sum(baseline.values()) / len(baseline)
    all_results["baseline"] = {"tokens": 576, **baseline}

    # --- B) Adaptive TCP (new wide range) ---
    logger.info("\n=== Adaptive TCP (Wide Range) ===")
    adaptive = {}
    adaptive_tokens = []
    adaptive_complexities = []
    for bm in benchmarks:
        if bm not in datasets:
            continue
        correct = 0
        bm_tokens = []
        bm_complexities = []
        for sample in tqdm(datasets[bm][:max_samples], desc=f"adaptive/{bm}"):
            try:
                result = model.generate_with_compression(
                    sample["image"], sample["question"],
                    max_new_tokens=_max_tokens(bm))
                if check_answer(result["answer"], sample["answer"], bm):
                    correct += 1
                bm_tokens.append(result.get("kept_tokens", 576))
                bm_complexities.append(result.get("complexity", 0.5))
            except Exception as e:
                bm_tokens.append(576)
                bm_complexities.append(0.5)
        acc = correct / len(datasets[bm][:max_samples]) * 100
        avg_tok = np.mean(bm_tokens)
        avg_c = np.mean(bm_complexities)
        adaptive[bm] = acc
        adaptive[f"{bm}_tokens"] = float(avg_tok)
        adaptive[f"{bm}_complexity"] = float(avg_c)
        adaptive_tokens.extend(bm_tokens)
        adaptive_complexities.extend(bm_complexities)
        logger.info(f"  {bm}: {acc:.1f}% | avg_tokens={avg_tok:.0f} | avg_complexity={avg_c:.3f}")
    adaptive["avg"] = sum(v for k, v in adaptive.items() if k in benchmarks) / len(benchmarks)
    adaptive["avg_tokens"] = float(np.mean(adaptive_tokens))
    adaptive["avg_complexity"] = float(np.mean(adaptive_complexities))
    all_results["adaptive_tcp"] = adaptive

    # --- C) Fixed compression at same average token count ---
    avg_adaptive_tokens = adaptive["avg_tokens"]
    fixed_keep_ratio = avg_adaptive_tokens / 576
    logger.info(f"\n=== Fixed Compression (keep={fixed_keep_ratio:.2f}, ~{avg_adaptive_tokens:.0f} tokens) ===")
    schedule_fixed = {
        18: int(576 * min(0.95, fixed_keep_ratio + 0.10)),
        26: int(576 * fixed_keep_ratio),
    }
    fixed = {}
    for bm in benchmarks:
        if bm not in datasets:
            continue
        correct = 0
        for sample in tqdm(datasets[bm][:max_samples], desc=f"fixed_{fixed_keep_ratio:.0%}/{bm}"):
            try:
                inputs = model._prepare_inputs(sample["image"], sample["question"])
                v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])
                inputs_embeds, vit_imp = model._get_inputs_embeds(inputs, return_vit_importance=True)
                attention_mask = torch.ones(inputs_embeds.shape[:2], device=model.device, dtype=torch.long)
                past_kv, hidden, pos_ids, stats = model.pruner.prefill(
                    model.model, inputs_embeds, v_start, v_end,
                    schedule_fixed, attention_mask, vit_importance=vit_imp)
                eos = model.processor.tokenizer.eos_token_id or 2
                gen_ids = model.pruner.generate(model.model, past_kv, hidden, pos_ids,
                                                 max_new_tokens=_max_tokens(bm), eos_token_id=eos)
                ans = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
                if check_answer(ans, sample["answer"], bm):
                    correct += 1
            except Exception as e:
                pass
        acc = correct / len(datasets[bm][:max_samples]) * 100
        fixed[bm] = acc
        logger.info(f"  {bm}: {acc:.1f}%")
    fixed["avg"] = sum(fixed.values()) / len(fixed)
    fixed["tokens"] = int(avg_adaptive_tokens)
    all_results[f"fixed_{fixed_keep_ratio:.2f}"] = fixed

    # --- D) Fixed at several reference points ---
    for keep_pct in [0.35, 0.50, 0.70]:
        logger.info(f"\n=== Fixed Compression (keep={keep_pct:.0%}) ===")
        sched = {18: int(576 * min(0.95, keep_pct + 0.10)), 26: int(576 * keep_pct)}
        fixed_ref = {}
        for bm in benchmarks:
            if bm not in datasets:
                continue
            correct = 0
            for sample in tqdm(datasets[bm][:max_samples], desc=f"fixed_{keep_pct:.0%}/{bm}"):
                try:
                    inputs = model._prepare_inputs(sample["image"], sample["question"])
                    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])
                    inputs_embeds, vit_imp = model._get_inputs_embeds(inputs, return_vit_importance=True)
                    attention_mask = torch.ones(inputs_embeds.shape[:2], device=model.device, dtype=torch.long)
                    past_kv, hidden, pos_ids, stats = model.pruner.prefill(
                        model.model, inputs_embeds, v_start, v_end,
                        sched, attention_mask, vit_importance=vit_imp)
                    eos = model.processor.tokenizer.eos_token_id or 2
                    gen_ids = model.pruner.generate(model.model, past_kv, hidden, pos_ids,
                                                     max_new_tokens=_max_tokens(bm), eos_token_id=eos)
                    ans = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
                    if check_answer(ans, sample["answer"], bm):
                        correct += 1
                except Exception as e:
                    pass
            acc = correct / len(datasets[bm][:max_samples]) * 100
            fixed_ref[bm] = acc
            logger.info(f"  {bm}: {acc:.1f}%")
        fixed_ref["avg"] = sum(fixed_ref.values()) / len(fixed_ref)
        fixed_ref["tokens"] = int(576 * keep_pct)
        all_results[f"fixed_{keep_pct:.0%}"] = fixed_ref

    return all_results


# =============================================================================
# Experiment 2: CD at High Compression
# =============================================================================

def run_cd_at_high_compression(model, datasets, benchmarks, output_dir, max_samples):
    """Test context distillation at high compression rates."""
    logger.info("=" * 70)
    logger.info("EXPERIMENT 2: CONTEXT DISTILLATION AT HIGH COMPRESSION")
    logger.info("=" * 70)

    results = {}
    original_cd = model.pruner._context_distill

    def noop_cd(hidden_states, importance, keep_indices, v_start, v_end, distill_weight=0.15):
        return hidden_states

    for keep_pct in [0.50, 0.35]:
        sched = {18: int(576 * min(0.95, keep_pct + 0.15)), 26: int(576 * keep_pct)}

        for cd_name, cd_fn in [("no_cd", noop_cd), ("nearest_neighbor_cd", original_cd)]:
            model.pruner._context_distill = cd_fn
            label = f"{cd_name}_keep{keep_pct:.0%}"
            logger.info(f"\n=== {label} (layer26={sched[26]}) ===")

            config_results = {}
            for bm in benchmarks:
                if bm not in datasets:
                    continue
                correct = 0
                for sample in tqdm(datasets[bm][:max_samples], desc=f"{label}/{bm}"):
                    try:
                        inputs = model._prepare_inputs(sample["image"], sample["question"])
                        v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])
                        inputs_embeds, vit_imp = model._get_inputs_embeds(inputs, return_vit_importance=True)
                        attention_mask = torch.ones(inputs_embeds.shape[:2], device=model.device, dtype=torch.long)
                        past_kv, hidden, pos_ids, stats = model.pruner.prefill(
                            model.model, inputs_embeds, v_start, v_end,
                            sched, attention_mask, vit_importance=vit_imp)
                        eos = model.processor.tokenizer.eos_token_id or 2
                        gen_ids = model.pruner.generate(model.model, past_kv, hidden, pos_ids,
                                                         max_new_tokens=_max_tokens(bm), eos_token_id=eos)
                        ans = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
                        if check_answer(ans, sample["answer"], bm):
                            correct += 1
                    except Exception as e:
                        pass
                acc = correct / len(datasets[bm][:max_samples]) * 100
                config_results[bm] = acc
                logger.info(f"  {bm}: {acc:.1f}%")
            config_results["avg"] = sum(config_results.values()) / len(config_results)
            config_results["tokens"] = sched[26]
            results[label] = config_results

    # Restore original CD
    model.pruner._context_distill = original_cd
    return results


# =============================================================================
# Main
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["adaptive", "cd", "all"])
    parser.add_argument("--model_path", type=str, default="./models/llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/adaptive")
    parser.add_argument("--max_samples", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    benchmarks = ["pope", "textvqa", "mmbench", "scienceqa", "mme"]
    datasets = load_benchmarks(args.data_dir, benchmarks, args.max_samples)

    model = LLaVATAPSModel(args.model_path, tcp_checkpoint="./checkpoints/tcp_light.pt")

    if args.experiment in ("adaptive", "all"):
        results = run_adaptive_vs_fixed(model, datasets, benchmarks, args.output_dir, args.max_samples)
        with open(os.path.join(args.output_dir, "adaptive_vs_fixed.json"), "w") as f:
            json.dump(results, f, indent=2)

        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("ADAPTIVE vs FIXED SUMMARY")
        logger.info("=" * 80)
        logger.info(f"{'Method':<25} {'Tokens':>7} {'POPE':>7} {'TextVQA':>8} {'MMBench':>8} {'SciQA':>7} {'MME':>7} {'Avg':>7}")
        logger.info("-" * 80)
        for name, r in results.items():
            tok = r.get("tokens", r.get("avg_tokens", "?"))
            logger.info(f"{name:<25} {tok:>7} {r.get('pope',0):>7.1f} {r.get('textvqa',0):>8.1f} "
                         f"{r.get('mmbench',0):>8.1f} {r.get('scienceqa',0):>7.1f} {r.get('mme',0):>7.1f} {r.get('avg',0):>7.1f}")

    if args.experiment in ("cd", "all"):
        results_cd = run_cd_at_high_compression(model, datasets, benchmarks, args.output_dir, args.max_samples)
        with open(os.path.join(args.output_dir, "cd_high_compression.json"), "w") as f:
            json.dump(results_cd, f, indent=2)

        logger.info("\n" + "=" * 70)
        logger.info("CD AT HIGH COMPRESSION SUMMARY")
        logger.info("=" * 70)
        for name, r in results_cd.items():
            logger.info(f"{name:<30} tokens={r.get('tokens','?'):>4} | "
                         + " | ".join(f"{bm}={r.get(bm,0):.1f}" for bm in benchmarks)
                         + f" | avg={r.get('avg',0):.1f}")

    logger.info(f"\nAll experiments done. Results in {args.output_dir}/")


if __name__ == "__main__":
    main()
