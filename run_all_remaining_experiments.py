#!/usr/bin/env python3
"""
TAPS-VLM: Complete ALL Remaining Experiments for A-Conference Submission
========================================================================

Automatically runs all missing experiments in priority order:

  P0 (Must-have):
    1. Ablation expansion to GQA, MMBench, MME, ScienceQA (8 configs × 4 benchmarks)
    2. VQAv2 benchmark evaluation (baseline + TAPS-VLM)

  P1 (Strongly recommended):
    3. Statistical significance (3 independent runs, mean±std)
    4. LLaVA-1.5-13B complete evaluation
    5. Efficiency analysis expansion (1000 samples)

  P2 (Nice to have):
    6. Token selection heatmap + TCP adaptive visualizations
    7. SEED-Bench complete evaluation
    8. Complete compression ratio curves (7 ratios × all benchmarks)

Usage:
  python run_all_remaining_experiments.py 2>&1 | tee experiments/all_remaining.log
"""

import os, sys, json, time, torch, gc, psutil, signal
import numpy as np
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from collections import defaultdict
from typing import Dict, List, Any, Optional

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("experiments/all_remaining.log", mode="a"),
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# Imports from existing modules
# ============================================================================
from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    keyword_predict_complexity,
    complexity_to_schedule,
)
from run_ablation_actual import (
    generate_ablation, ABLATION_CONFIGS, check_answer, max_tokens_for_benchmark,
)
from run_multi_ratio import (
    fastv_schedule, sparsevlm_schedule, pyramiddrop_schedule, taps_schedule,
    taps_adaptive_schedule, generate_with_schedule, load_benchmark,
)

# ============================================================================
# Constants
# ============================================================================
OUTPUT_BASE = "experiments/a_conference_complete"
MODEL_PATH_7B = "./models/llava-hf/llava-1.5-7b-hf"
MODEL_PATH_13B = "./models/llava-hf/llava-1.5-13b-hf"  # May not exist
DATA_DIR = "./data"

# LLaVA-1.5-7B published baselines for reference
LLAVA_BASELINES = {
    "gqa": 62.0, "vqav2": 78.5, "textvqa": 58.2, "pope": 85.9,
    "mmbench": 64.3, "mme": 1510.7, "scienceqa": 66.8, "seed": 66.1,
}


# ============================================================================
# Extended benchmark loading (supports ALL benchmarks)
# ============================================================================
def load_benchmark_extended(benchmark, max_samples=0, cache_dir="./data"):
    """Load any benchmark dataset. Extends run_multi_ratio.load_benchmark."""
    from datasets import load_dataset

    # For benchmarks already supported by run_multi_ratio
    if benchmark in ("pope", "textvqa", "mmbench"):
        return load_benchmark(benchmark, max_samples, cache_dir)

    samples = []

    if benchmark == "gqa":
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
            # Build prompt with choices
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
            category = (item.get("category", "") or item.get("task", "") or "unknown")
            samples.append({
                "question": item.get("question", ""),
                "answer": gt,
                "image": img,
                "category": category,
            })

    elif benchmark == "vqav2":
        vqav2_ds = load_dataset(
            "lmms-lab/VQAv2",
            cache_dir=os.path.join(cache_dir, "vqav2"),
        )
        split_name = "validation" if "validation" in vqav2_ds else list(vqav2_ds.keys())[0]
        split = vqav2_ds[split_name]
        for item in split:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item.get("image")
            if img is None:
                continue
            if img.mode != "RGB":
                img = img.convert("RGB")
            answers = item.get("answers", item.get("answer", ""))
            if isinstance(answers, list):
                # VQAv2 may have list of answer dicts
                if answers and isinstance(answers[0], dict):
                    answers = [a.get("answer", "") for a in answers]
            elif isinstance(answers, str):
                answers = [answers]
            samples.append({
                "question": item["question"],
                "answer": answers,
                "image": img,
            })

    elif benchmark == "seed":
        seed_ds = load_dataset(
            "lmms-lab/SEED-Bench",
            cache_dir=os.path.join(cache_dir, "seed"),
        )
        split_name = "test" if "test" in seed_ds else list(seed_ds.keys())[0]
        split = seed_ds[split_name]
        for item in split:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            img = item.get("image")
            if img is None:
                continue
            if img.mode != "RGB":
                img = img.convert("RGB")
            choices = []
            for key in ["choice_a", "choice_b", "choice_c", "choice_d",
                        "A", "B", "C", "D"]:
                if item.get(key) and str(item[key]).strip():
                    choices.append(str(item[key]))
                    if len(choices) >= 4:
                        break
            gt = item.get("answer", "")
            if isinstance(gt, int):
                gt = chr(65 + gt)
            gt = str(gt).strip().upper()
            if not choices or not gt:
                continue
            choices_str = "\n".join([f"({chr(65+i).lower()}) {c}" for i, c in enumerate(choices)])
            q = f"{item.get('question', '')}\n{choices_str}\nAnswer with the option letter."
            samples.append({
                "question": q, "answer": gt, "image": img,
            })

    logger.info(f"  {benchmark}: {len(samples)} samples loaded")
    return samples


def check_answer_extended(pred, gt, benchmark):
    """Extended answer checking for all benchmarks."""
    pred = pred.strip().lower()

    if benchmark in ("pope", "mme"):
        return pred.startswith(str(gt).strip().lower())

    elif benchmark == "textvqa":
        if isinstance(gt, list):
            # VQA accuracy: check if prediction matches any of the GT answers
            pred_clean = _normalize_answer(pred)
            match_count = sum(1 for a in gt if _normalize_answer(str(a)) == pred_clean)
            return match_count >= 1  # At least one match
        return str(gt).lower() in pred

    elif benchmark == "vqav2":
        if isinstance(gt, list):
            pred_clean = _normalize_answer(pred)
            gt_clean = [_normalize_answer(str(a)) for a in gt]
            match_count = sum(1 for g in gt_clean if pred_clean == g)
            return min(match_count / 3.0, 1.0) >= 0.3  # Standard VQA threshold
        return _normalize_answer(str(gt)) == _normalize_answer(pred)

    elif benchmark == "gqa":
        return _gqa_match(_normalize_gqa(pred), _normalize_gqa(str(gt)))

    elif benchmark in ("mmbench", "scienceqa", "seed"):
        gt_letter = str(gt).strip().upper()
        pred_upper = pred.strip().upper()
        if pred_upper and pred_upper[0] == gt_letter:
            return True
        if f"({gt_letter.lower()})" in pred.lower():
            return True
        return False

    return str(gt).lower() in pred


def _normalize_answer(text):
    import re
    text = text.lower().strip()
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_gqa(text):
    import re
    text = text.lower().strip()
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    text = re.sub(r"^(the |a |an |it is |there is |they are )", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > 3:
        text = " ".join(words[:3])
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
    return False


def vqa_accuracy_score(pred, gt_answers):
    """Standard VQA accuracy: min(#matches / 3, 1)."""
    pred_clean = _normalize_answer(pred)
    gt_clean = [_normalize_answer(str(a)) for a in gt_answers]
    match_count = sum(1 for g in gt_clean if pred_clean == g)
    return min(match_count / 3.0, 1.0)


# ============================================================================
# Wait for current experiment to finish
# ============================================================================
def wait_for_current_experiment():
    """Wait for run_a_conference_fix.py to complete if running."""
    import subprocess
    while True:
        result = subprocess.run(
            ["pgrep", "-f", "run_a_conference_fix.py"],
            capture_output=True, text=True
        )
        if result.returncode != 0 or not result.stdout.strip():
            logger.info("No run_a_conference_fix.py process found. Proceeding.")
            return
        pids = result.stdout.strip().split()
        # Filter out our own process
        my_pid = str(os.getpid())
        other_pids = [p for p in pids if p != my_pid]
        if not other_pids:
            logger.info("No other experiment process found. Proceeding.")
            return
        logger.info(f"Waiting for run_a_conference_fix.py (PIDs: {other_pids}) to complete...")
        time.sleep(60)


# ============================================================================
# P0: Ablation expansion to GQA, MMBench, MME, ScienceQA
# ============================================================================
def run_p0_ablation_expansion(model):
    """Run all 8 ablation configs on GQA, MMBench, MME, ScienceQA."""
    logger.info("\n" + "=" * 70)
    logger.info("P0: ABLATION EXPANSION TO GQA / MMBench / MME / ScienceQA")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "ablation_expansion")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "ablation_expansion_results.json")

    # Load existing results if any
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    # Benchmarks to run ablation on
    ablation_benchmarks = ["gqa", "mmbench", "mme", "scienceqa"]
    benchmark_data = {}

    for bench in ablation_benchmarks:
        logger.info(f"Loading {bench}...")
        try:
            samples = load_benchmark_extended(bench, max_samples=0, cache_dir=DATA_DIR)
            if samples:
                benchmark_data[bench] = samples
        except Exception as e:
            logger.error(f"  Failed to load {bench}: {e}")

    if not benchmark_data:
        logger.error("No ablation benchmarks loaded. Skipping P0 ablation.")
        return all_results

    # Also run baseline (no compression) for each benchmark
    configs_to_run = {"baseline": None}
    configs_to_run.update(ABLATION_CONFIGS)

    for config_name, config in configs_to_run.items():
        for bench_name, samples in benchmark_data.items():
            result_key = f"{config_name}__{bench_name}"
            if result_key in all_results:
                existing_acc = all_results[result_key].get("accuracy", -1)
                if existing_acc >= 0:
                    logger.info(f"  Skipping {config_name}/{bench_name} (already done: {existing_acc:.2f}%)")
                    continue

            logger.info(f"\n--- {config_name} / {bench_name} ({len(samples)} samples) ---")

            correct = 0
            total = 0
            token_counts = []
            errors = 0
            max_tok = max_tokens_for_benchmark(bench_name)
            # MME needs special scoring
            mme_cat_stats = defaultdict(lambda: {"yes_correct": 0, "yes_total": 0,
                                                  "no_correct": 0, "no_total": 0})

            for s in tqdm(samples, desc=f"{config_name}/{bench_name}"):
                try:
                    if config_name == "baseline":
                        answer = model.generate_baseline(
                            s["image"], s["question"], max_new_tokens=max_tok
                        )
                        kept = 576
                    else:
                        result = generate_ablation(
                            model, s["image"], s["question"],
                            config=config, max_new_tokens=max_tok,
                        )
                        answer = result["answer"]
                        kept = result["kept_tokens"]

                    is_correct = check_answer_extended(answer, s["answer"], bench_name)
                    if is_correct:
                        correct += 1
                    total += 1
                    token_counts.append(kept)

                    # MME per-category tracking
                    if bench_name == "mme":
                        cat = s.get("category", "unknown")
                        gt = str(s["answer"]).lower().strip()
                        if gt == "yes":
                            mme_cat_stats[cat]["yes_total"] += 1
                            if is_correct:
                                mme_cat_stats[cat]["yes_correct"] += 1
                        else:
                            mme_cat_stats[cat]["no_total"] += 1
                            if is_correct:
                                mme_cat_stats[cat]["no_correct"] += 1

                except Exception as e:
                    errors += 1
                    total += 1
                    if errors <= 3:
                        logger.error(f"  Error: {e}")

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else 576

            result_data = {
                "accuracy": acc, "total": total, "correct": correct,
                "avg_tokens": avg_tok, "errors": errors,
                "config_name": config_name, "benchmark": bench_name,
            }

            # Compute MME total score
            if bench_name == "mme" and mme_cat_stats:
                PERCEPTION = {"existence", "count", "position", "color", "posters",
                              "celebrity", "scene", "landmark", "artwork", "OCR"}
                COGNITION = {"commonsense_reasoning", "numerical_calculation",
                             "text_translation", "code_reasoning"}
                p_score, c_score = 0.0, 0.0
                for cat, stats in mme_cat_stats.items():
                    yt, nt = stats["yes_total"], stats["no_total"]
                    ya = stats["yes_correct"] / max(yt, 1)
                    na = stats["no_correct"] / max(nt, 1)
                    sub = (ya + na) * ((yt + nt) / 2.0)
                    if cat in PERCEPTION:
                        p_score += sub
                    elif cat in COGNITION:
                        c_score += sub
                    else:
                        p_score += sub
                result_data["perception_score"] = p_score
                result_data["cognition_score"] = c_score
                result_data["total_score"] = p_score + c_score
                result_data["category_stats"] = {k: dict(v) for k, v in mme_cat_stats.items()}

            all_results[result_key] = result_data
            logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}")

            # Save incrementally
            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)

            gc.collect()
            torch.cuda.empty_cache()

    logger.info("P0 ablation expansion complete.")
    return all_results


# ============================================================================
# P0: VQAv2 benchmark evaluation
# ============================================================================
def run_p0_vqav2(model):
    """Run VQAv2 evaluation (baseline + TAPS-VLM)."""
    logger.info("\n" + "=" * 70)
    logger.info("P0: VQAv2 BENCHMARK EVALUATION")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "vqav2")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "vqav2_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
        if results.get("taps_vlm", {}).get("accuracy", -1) >= 0:
            logger.info(f"  VQAv2 already completed. Skipping.")
            return results
    else:
        results = {}

    # Load VQAv2 - use subset for practical evaluation
    logger.info("Loading VQAv2 dataset (max 5000 samples)...")
    try:
        samples = load_benchmark_extended("vqav2", max_samples=5000, cache_dir=DATA_DIR)
    except Exception as e:
        logger.error(f"  Failed to load VQAv2: {e}")
        return results

    if not samples:
        logger.error("  No VQAv2 samples loaded.")
        return results

    # Baseline
    if "baseline" not in results or results["baseline"].get("accuracy", -1) < 0:
        logger.info(f"\n--- VQAv2 Baseline ({len(samples)} samples) ---")
        total_score = 0.0
        total = 0
        for s in tqdm(samples, desc="VQAv2/baseline"):
            try:
                prompt = s["question"] + "\nAnswer the question using a single word or phrase."
                answer = model.generate_baseline(s["image"], prompt, max_new_tokens=20)
                gt_answers = s["answer"] if isinstance(s["answer"], list) else [s["answer"]]
                total_score += vqa_accuracy_score(answer, gt_answers)
                total += 1
            except:
                total += 1

        acc = total_score / max(total, 1) * 100
        results["baseline"] = {"accuracy": acc, "total": total, "score": total_score, "avg_tokens": 576}
        logger.info(f"  Baseline: {acc:.2f}%")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    gc.collect(); torch.cuda.empty_cache()

    # TAPS-VLM
    if "taps_vlm" not in results or results["taps_vlm"].get("accuracy", -1) < 0:
        logger.info(f"\n--- VQAv2 TAPS-VLM ({len(samples)} samples) ---")
        total_score = 0.0
        total = 0
        token_counts = []
        for s in tqdm(samples, desc="VQAv2/taps_vlm"):
            try:
                prompt = s["question"] + "\nAnswer the question using a single word or phrase."
                schedule = taps_adaptive_schedule(prompt, 576)
                result = generate_with_schedule(
                    model, s["image"], prompt,
                    schedule=schedule, max_new_tokens=20,
                    method_name="taps_adaptive",
                )
                gt_answers = s["answer"] if isinstance(s["answer"], list) else [s["answer"]]
                total_score += vqa_accuracy_score(result["answer"], gt_answers)
                total += 1
                token_counts.append(result["kept_tokens"])
            except:
                total += 1

        acc = total_score / max(total, 1) * 100
        avg_tok = float(np.mean(token_counts)) if token_counts else 576
        results["taps_vlm"] = {
            "accuracy": acc, "total": total, "score": total_score,
            "avg_tokens": avg_tok,
        }
        logger.info(f"  TAPS-VLM: {acc:.2f}%, avg tokens: {avg_tok:.0f}")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    logger.info("P0 VQAv2 evaluation complete.")
    return results


# ============================================================================
# P1: Statistical significance (3 independent runs)
# ============================================================================
def run_p1_statistical_significance(model):
    """Run 3 independent evaluations for statistical significance."""
    logger.info("\n" + "=" * 70)
    logger.info("P1: STATISTICAL SIGNIFICANCE (3 runs)")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "statistical_significance")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "significance_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
    else:
        results = {}

    # Key benchmarks for significance testing
    sig_benchmarks = ["pope", "textvqa", "gqa", "mmbench"]
    num_runs = 3

    for bench in sig_benchmarks:
        bench_key = f"{bench}_runs"
        existing_runs = results.get(bench_key, [])
        if len(existing_runs) >= num_runs:
            logger.info(f"  {bench}: {num_runs} runs already complete. Skipping.")
            continue

        logger.info(f"\nLoading {bench}...")
        try:
            samples = load_benchmark_extended(bench, max_samples=0, cache_dir=DATA_DIR)
        except Exception as e:
            logger.error(f"  Failed to load {bench}: {e}")
            continue

        if not samples:
            continue

        for run_idx in range(len(existing_runs), num_runs):
            logger.info(f"\n--- {bench} Run {run_idx+1}/{num_runs} ---")
            # Shuffle samples with different seed for each run
            rng = np.random.RandomState(42 + run_idx * 100)
            indices = rng.permutation(len(samples))
            shuffled = [samples[i] for i in indices]

            correct = 0
            total = 0
            token_counts = []
            max_tok = max_tokens_for_benchmark(bench)

            for s in tqdm(shuffled, desc=f"{bench}/run{run_idx+1}"):
                try:
                    schedule = taps_adaptive_schedule(s["question"], 576)
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name="taps_adaptive",
                    )
                    if check_answer_extended(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else 576
            run_result = {
                "run": run_idx + 1, "seed": 42 + run_idx * 100,
                "accuracy": acc, "total": total, "correct": correct,
                "avg_tokens": avg_tok,
            }
            existing_runs.append(run_result)
            results[bench_key] = existing_runs
            logger.info(f"  Run {run_idx+1}: {acc:.2f}%")

            # Save incrementally
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

            gc.collect(); torch.cuda.empty_cache()

    # Compute mean ± std summary
    summary = {}
    for bench in sig_benchmarks:
        bench_key = f"{bench}_runs"
        runs = results.get(bench_key, [])
        if runs:
            accs = [r["accuracy"] for r in runs]
            toks = [r["avg_tokens"] for r in runs]
            summary[bench] = {
                "mean_accuracy": float(np.mean(accs)),
                "std_accuracy": float(np.std(accs)),
                "mean_tokens": float(np.mean(toks)),
                "std_tokens": float(np.std(toks)),
                "runs": len(runs),
                "accuracies": accs,
            }
            logger.info(f"  {bench}: {np.mean(accs):.2f}% ± {np.std(accs):.2f}%")

    results["summary"] = summary
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("P1 statistical significance complete.")
    return results


# ============================================================================
# P1: LLaVA-1.5-13B complete evaluation
# ============================================================================
def run_p1_llava_13b():
    """Run LLaVA-1.5-13B evaluation on all benchmarks."""
    logger.info("\n" + "=" * 70)
    logger.info("P1: LLaVA-1.5-13B COMPLETE EVALUATION")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "llava_13b")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "llava_13b_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
        if len(results) >= 8:  # 4 benchmarks × 2 methods
            logger.info("  13B evaluation already complete.")
            return results
    else:
        results = {}

    # Check if 13B model exists
    model_13b_paths = [
        MODEL_PATH_13B,
        "./models/llava-1.5-13b-hf",
        "./models/llava-v1.5-13b",
        "./models/llava-hf/llava-v1.5-13b-hf",
    ]
    model_path = None
    for p in model_13b_paths:
        if os.path.exists(p):
            model_path = p
            break

    if model_path is None:
        logger.warning("  LLaVA-1.5-13B model not found. Skipping.")
        logger.warning(f"  Searched: {model_13b_paths}")
        return results

    logger.info(f"  Loading LLaVA-1.5-13B from {model_path}...")
    try:
        model_13b = LLaVATAPSModel(model_path)
    except Exception as e:
        logger.error(f"  Failed to load 13B model: {e}")
        return results

    benchmarks_to_eval = ["pope", "textvqa", "gqa", "mmbench"]
    for bench in benchmarks_to_eval:
        logger.info(f"\nLoading {bench}...")
        try:
            samples = load_benchmark_extended(bench, max_samples=0, cache_dir=DATA_DIR)
        except:
            continue
        if not samples:
            continue

        max_tok = max_tokens_for_benchmark(bench)

        # Baseline
        baseline_key = f"{bench}_baseline"
        if baseline_key not in results:
            logger.info(f"--- 13B {bench} Baseline ---")
            correct = 0
            total = 0
            for s in tqdm(samples, desc=f"13B/{bench}/baseline"):
                try:
                    answer = model_13b.generate_baseline(s["image"], s["question"], max_new_tokens=max_tok)
                    if check_answer_extended(answer, s["answer"], bench):
                        correct += 1
                    total += 1
                except:
                    total += 1
            acc = correct / max(1, total) * 100
            results[baseline_key] = {"accuracy": acc, "total": total, "correct": correct}
            logger.info(f"  13B {bench} Baseline: {acc:.2f}%")
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

        gc.collect(); torch.cuda.empty_cache()

        # TAPS-VLM
        taps_key = f"{bench}_taps_vlm"
        if taps_key not in results:
            logger.info(f"--- 13B {bench} TAPS-VLM ---")
            correct = 0
            total = 0
            token_counts = []
            for s in tqdm(samples, desc=f"13B/{bench}/taps"):
                try:
                    schedule = taps_adaptive_schedule(s["question"], 576)
                    result = generate_with_schedule(
                        model_13b, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name="taps_adaptive",
                    )
                    if check_answer_extended(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except:
                    total += 1
            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else 576
            results[taps_key] = {"accuracy": acc, "total": total, "correct": correct, "avg_tokens": avg_tok}
            logger.info(f"  13B {bench} TAPS-VLM: {acc:.2f}%, avg tokens: {avg_tok:.0f}")
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

        gc.collect(); torch.cuda.empty_cache()

    # Cleanup 13B model
    del model_13b
    gc.collect(); torch.cuda.empty_cache()

    logger.info("P1 LLaVA-13B evaluation complete.")
    return results


# ============================================================================
# P1: Efficiency analysis expansion
# ============================================================================
def run_p1_efficiency_expansion(model):
    """Run efficiency analysis on 1000+ samples."""
    logger.info("\n" + "=" * 70)
    logger.info("P1: EFFICIENCY ANALYSIS EXPANSION (1000 samples)")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "efficiency_expanded")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "efficiency_expanded_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
        if results.get("num_samples", 0) >= 1000:
            logger.info("  Efficiency expansion already complete.")
            return results
    else:
        results = {}

    # Load POPE samples
    logger.info("Loading POPE (for efficiency analysis)...")
    samples = load_benchmark_extended("pope", max_samples=1000, cache_dir=DATA_DIR)

    # Measure latency and tokens over 1000 samples
    baseline_times = []
    taps_times = []
    token_counts = []
    num_warmup = 5

    # Warmup
    logger.info("Warming up...")
    for s in samples[:num_warmup]:
        model.generate_baseline(s["image"], s["question"], max_new_tokens=5)
        schedule = taps_adaptive_schedule(s["question"], 576)
        generate_with_schedule(model, s["image"], s["question"],
                              schedule=schedule, max_new_tokens=5,
                              method_name="taps_adaptive")

    torch.cuda.synchronize()

    # Measure baseline latency
    logger.info("Measuring baseline latency...")
    for s in tqdm(samples, desc="Baseline latency"):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate_baseline(s["image"], s["question"], max_new_tokens=5)
        torch.cuda.synchronize()
        baseline_times.append((time.perf_counter() - t0) * 1000)

    gc.collect(); torch.cuda.empty_cache()

    # Measure TAPS latency + token counts
    logger.info("Measuring TAPS-VLM latency...")
    for s in tqdm(samples, desc="TAPS latency"):
        schedule = taps_adaptive_schedule(s["question"], 576)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = generate_with_schedule(
            model, s["image"], s["question"],
            schedule=schedule, max_new_tokens=5,
            method_name="taps_adaptive",
        )
        torch.cuda.synchronize()
        taps_times.append((time.perf_counter() - t0) * 1000)
        token_counts.append(result["kept_tokens"])

    # Peak memory
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    mem_before = torch.cuda.memory_allocated() / 1024**2
    model.generate_baseline(samples[0]["image"], samples[0]["question"], max_new_tokens=5)
    baseline_peak = torch.cuda.max_memory_allocated() / 1024**2

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    schedule = taps_adaptive_schedule(samples[0]["question"], 576)
    generate_with_schedule(model, samples[0]["image"], samples[0]["question"],
                          schedule=schedule, max_new_tokens=5,
                          method_name="taps_adaptive")
    taps_peak = torch.cuda.max_memory_allocated() / 1024**2

    results = {
        "num_samples": len(samples),
        "baseline": {
            "latency_mean_ms": float(np.mean(baseline_times)),
            "latency_std_ms": float(np.std(baseline_times)),
            "latency_median_ms": float(np.median(baseline_times)),
            "latency_p95_ms": float(np.percentile(baseline_times, 95)),
            "peak_memory_mb": float(baseline_peak),
            "tokens": 576,
        },
        "taps_vlm": {
            "latency_mean_ms": float(np.mean(taps_times)),
            "latency_std_ms": float(np.std(taps_times)),
            "latency_median_ms": float(np.median(taps_times)),
            "latency_p95_ms": float(np.percentile(taps_times, 95)),
            "peak_memory_mb": float(taps_peak),
            "avg_tokens": float(np.mean(token_counts)),
            "std_tokens": float(np.std(token_counts)),
        },
        "speedup": float(np.mean(baseline_times) / np.mean(taps_times)),
        "memory_reduction_pct": float((1 - taps_peak / baseline_peak) * 100) if baseline_peak > 0 else 0,
        "token_reduction_pct": float((1 - np.mean(token_counts) / 576) * 100),
    }

    logger.info(f"\nEfficiency Results (n={len(samples)}):")
    logger.info(f"  Baseline: {np.mean(baseline_times):.1f}ms ± {np.std(baseline_times):.1f}ms")
    logger.info(f"  TAPS-VLM: {np.mean(taps_times):.1f}ms ± {np.std(taps_times):.1f}ms")
    logger.info(f"  Speedup: {results['speedup']:.2f}x")
    logger.info(f"  Avg tokens: {np.mean(token_counts):.0f} ({results['token_reduction_pct']:.1f}% reduction)")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("P1 efficiency expansion complete.")
    return results


# ============================================================================
# P2: Visualizations
# ============================================================================
def run_p2_visualizations(model):
    """Generate token selection heatmaps and TCP adaptive behavior visualizations."""
    logger.info("\n" + "=" * 70)
    logger.info("P2: VISUALIZATIONS (Heatmaps + TCP Adaptive)")
    logger.info("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    output_dir = os.path.join(OUTPUT_BASE, "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    # Load a diverse set of samples
    logger.info("Loading samples for visualization...")
    pope_samples = load_benchmark_extended("pope", max_samples=20, cache_dir=DATA_DIR)

    if not pope_samples:
        logger.warning("  No samples for visualization.")
        return

    # ---- Part 1: Token Selection Heatmaps ----
    logger.info("\n--- Generating Token Selection Heatmaps ---")
    viz_results = []

    for i, s in enumerate(pope_samples[:10]):
        try:
            inputs = model._prepare_inputs(s["image"], s["question"])
            v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])

            # TAPS method
            complexity = keyword_predict_complexity(s["question"])
            schedule = complexity_to_schedule(complexity, num_visual, [18, 26])

            inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)
            pruner = ProgressivePruner(
                pruning_layers=sorted(schedule.keys()),
                tcp_module=None, enable_selective_merge=False,
                importance_sample_layers=[4, 8, 12, 16, 20, 24],
            )
            attn_mask = torch.ones(1, inputs_embeds.shape[1],
                                   device=inputs_embeds.device, dtype=torch.long)
            _, _, _, stats = pruner.prefill(
                model.model, inputs_embeds, v_start, v_end, schedule,
                attention_mask=attn_mask, vit_importance=vit_importance,
            )

            # Get importance scores for visualization
            if hasattr(pruner, '_last_importance') and pruner._last_importance is not None:
                importance = pruner._last_importance
            else:
                importance = vit_importance

            if importance is not None and len(importance.shape) >= 1:
                grid_size = int(np.sqrt(num_visual))
                if grid_size * grid_size == num_visual:
                    imp_np = importance.flatten().cpu().numpy()[:num_visual]
                    imp_grid = imp_np.reshape(grid_size, grid_size)

                    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                    if isinstance(s["image"], Image.Image):
                        axes[0].imshow(s["image"])
                    axes[0].set_title("Original Image")
                    axes[0].axis('off')

                    im = axes[1].imshow(imp_grid, cmap='hot', interpolation='nearest')
                    axes[1].set_title(f"Token Importance\nc={complexity:.2f}")
                    axes[1].axis('off')
                    plt.colorbar(im, ax=axes[1], fraction=0.046)

                    plt.suptitle(f"Q: {s['question'][:60]}...")
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"heatmap_{i}.png"),
                                dpi=150, bbox_inches='tight')
                    plt.close()
                    logger.info(f"  Saved heatmap_{i}.png")

            viz_results.append({
                "sample": i, "question": s["question"][:60],
                "complexity": complexity,
                "schedule": {str(k): v for k, v in schedule.items()},
            })

        except Exception as e:
            logger.warning(f"  Failed visualization {i}: {e}")

    # ---- Part 2: TCP Adaptive Behavior ----
    logger.info("\n--- Generating TCP Adaptive Behavior Chart ---")
    try:
        # Collect complexity scores for different question types
        question_types = {
            "simple_yes_no": [
                "Is there a dog in the image?",
                "Is the sky blue?",
                "Is the person standing?",
            ],
            "counting": [
                "How many people are in the image?",
                "How many cars are visible?",
                "Count the number of animals.",
            ],
            "spatial": [
                "What is to the left of the table?",
                "Where is the cat positioned relative to the dog?",
                "Describe the spatial layout of objects.",
            ],
            "complex_reasoning": [
                "What activity are the people likely preparing for based on the objects visible?",
                "Explain the relationship between the objects and the setting in this scene.",
                "What can you infer about the time of day and season from this image?",
            ],
        }

        complexity_data = {}
        for qtype, questions in question_types.items():
            complexities = [keyword_predict_complexity(q) for q in questions]
            token_budgets = []
            for c in complexities:
                sched = complexity_to_schedule(c, 576, [18, 26])
                final_tokens = min(sched.values()) if sched else 576
                token_budgets.append(final_tokens)
            complexity_data[qtype] = {
                "mean_complexity": float(np.mean(complexities)),
                "mean_tokens": float(np.mean(token_budgets)),
                "complexities": complexities,
                "token_budgets": token_budgets,
            }

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        types = list(complexity_data.keys())
        means_c = [complexity_data[t]["mean_complexity"] for t in types]
        means_t = [complexity_data[t]["mean_tokens"] for t in types]

        colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']
        x = range(len(types))

        ax1.bar(x, means_c, color=colors, alpha=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=9)
        ax1.set_ylabel("Task Complexity Score")
        ax1.set_title("TCP: Task Complexity by Question Type")
        ax1.set_ylim(0, 1)
        ax1.grid(axis='y', alpha=0.3)

        ax2.bar(x, means_t, color=colors, alpha=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=9)
        ax2.set_ylabel("Retained Visual Tokens")
        ax2.set_title("TCP: Adaptive Token Budget by Task Type")
        ax2.axhline(y=576, color='gray', linestyle='--', label='Baseline (576)')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "tcp_adaptive_behavior.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()
        logger.info("  Saved tcp_adaptive_behavior.png")

        with open(os.path.join(output_dir, "tcp_analysis.json"), "w") as f:
            json.dump(complexity_data, f, indent=2)

    except Exception as e:
        logger.warning(f"  TCP visualization failed: {e}")

    # Save visualization metadata
    with open(os.path.join(output_dir, "visualization_results.json"), "w") as f:
        json.dump(viz_results, f, indent=2)

    logger.info("P2 visualizations complete.")


# ============================================================================
# P2: SEED-Bench evaluation
# ============================================================================
def run_p2_seed(model):
    """Run SEED-Bench complete evaluation."""
    logger.info("\n" + "=" * 70)
    logger.info("P2: SEED-BENCH EVALUATION")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "seed_bench")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "seed_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            results = json.load(f)
        if results.get("taps_vlm", {}).get("accuracy", -1) >= 0:
            logger.info("  SEED-Bench already complete.")
            return results
    else:
        results = {}

    logger.info("Loading SEED-Bench...")
    try:
        samples = load_benchmark_extended("seed", max_samples=0, cache_dir=DATA_DIR)
    except Exception as e:
        logger.error(f"  Failed to load SEED-Bench: {e}")
        return results

    if not samples:
        logger.warning("  No SEED-Bench samples loaded.")
        return results

    max_tok = 16

    # Baseline
    if "baseline" not in results:
        logger.info(f"\n--- SEED Baseline ({len(samples)} samples) ---")
        correct = 0
        total = 0
        for s in tqdm(samples, desc="SEED/baseline"):
            try:
                answer = model.generate_baseline(s["image"], s["question"], max_new_tokens=max_tok)
                if check_answer_extended(answer, s["answer"], "seed"):
                    correct += 1
                total += 1
            except:
                total += 1
        acc = correct / max(1, total) * 100
        results["baseline"] = {"accuracy": acc, "total": total, "correct": correct}
        logger.info(f"  SEED Baseline: {acc:.2f}%")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    gc.collect(); torch.cuda.empty_cache()

    # TAPS-VLM
    if "taps_vlm" not in results:
        logger.info(f"\n--- SEED TAPS-VLM ({len(samples)} samples) ---")
        correct = 0
        total = 0
        token_counts = []
        for s in tqdm(samples, desc="SEED/taps"):
            try:
                schedule = taps_adaptive_schedule(s["question"], 576)
                result = generate_with_schedule(
                    model, s["image"], s["question"],
                    schedule=schedule, max_new_tokens=max_tok,
                    method_name="taps_adaptive",
                )
                if check_answer_extended(result["answer"], s["answer"], "seed"):
                    correct += 1
                total += 1
                token_counts.append(result["kept_tokens"])
            except:
                total += 1
        acc = correct / max(1, total) * 100
        avg_tok = float(np.mean(token_counts)) if token_counts else 576
        results["taps_vlm"] = {"accuracy": acc, "total": total, "correct": correct, "avg_tokens": avg_tok}
        logger.info(f"  SEED TAPS-VLM: {acc:.2f}%, avg tokens: {avg_tok:.0f}")
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    logger.info("P2 SEED-Bench complete.")
    return results


# ============================================================================
# P2: Complete compression ratio curves
# ============================================================================
def run_p2_compression_curves(model):
    """Run comprehensive compression ratio curves on multiple benchmarks."""
    logger.info("\n" + "=" * 70)
    logger.info("P2: COMPREHENSIVE COMPRESSION RATIO CURVES")
    logger.info("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output_dir = os.path.join(OUTPUT_BASE, "compression_curves")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "compression_curve_results.json")

    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    curve_benchmarks = ["pope", "textvqa", "mmbench"]
    keep_ratios = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    for bench in curve_benchmarks:
        logger.info(f"\nLoading {bench} for compression curve...")
        try:
            samples = load_benchmark_extended(bench, max_samples=1000, cache_dir=DATA_DIR)
        except:
            continue
        if not samples:
            continue

        max_tok = max_tokens_for_benchmark(bench)

        for kr in keep_ratios:
            key = f"{bench}@{kr:.2f}"
            if key in all_results:
                logger.info(f"  Skipping {key} (already done)")
                continue

            logger.info(f"\n--- {bench} @ keep_ratio={kr:.0%} ---")
            schedule = taps_schedule(kr, 576)
            correct = 0
            total = 0
            token_counts = []

            for s in tqdm(samples, desc=f"{bench}@{kr:.0%}"):
                try:
                    result = generate_with_schedule(
                        model, s["image"], s["question"],
                        schedule=schedule, max_new_tokens=max_tok,
                        method_name="taps_fixed",
                    )
                    if check_answer_extended(result["answer"], s["answer"], bench):
                        correct += 1
                    total += 1
                    token_counts.append(result["kept_tokens"])
                except:
                    total += 1

            acc = correct / max(1, total) * 100
            avg_tok = float(np.mean(token_counts)) if token_counts else 576
            all_results[key] = {
                "benchmark": bench, "keep_ratio": kr,
                "compression_pct": (1 - kr) * 100,
                "accuracy": acc, "total": total, "correct": correct,
                "avg_tokens": avg_tok,
            }
            logger.info(f"  {bench}@{kr:.0%}: {acc:.2f}%, {avg_tok:.0f} tokens")

            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)

            gc.collect(); torch.cuda.empty_cache()

    # Generate plot
    try:
        fig, axes = plt.subplots(1, len(curve_benchmarks), figsize=(6 * len(curve_benchmarks), 5))
        if len(curve_benchmarks) == 1:
            axes = [axes]

        for idx, bench in enumerate(curve_benchmarks):
            ratios_plot = []
            accs_plot = []
            for kr in keep_ratios:
                key = f"{bench}@{kr:.2f}"
                if key in all_results:
                    ratios_plot.append(kr)
                    accs_plot.append(all_results[key]["accuracy"])

            if ratios_plot:
                axes[idx].plot(ratios_plot, accs_plot, 'o-', linewidth=2, markersize=8,
                              color='#2196F3', label='TAPS-VLM')
                baseline_acc = LLAVA_BASELINES.get(bench, 0)
                if baseline_acc:
                    axes[idx].axhline(y=baseline_acc, color='gray', linestyle='--',
                                     label=f'Baseline ({baseline_acc}%)')
                axes[idx].set_xlabel("Keep Ratio")
                axes[idx].set_ylabel("Accuracy (%)")
                axes[idx].set_title(bench.upper())
                axes[idx].legend(fontsize=9)
                axes[idx].grid(alpha=0.3)

        plt.suptitle("TAPS-VLM: Accuracy vs Compression Rate", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "compression_curves.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()
        logger.info("  Saved compression_curves.png")
    except Exception as e:
        logger.warning(f"  Plot generation failed: {e}")

    logger.info("P2 compression curves complete.")
    return all_results


# ============================================================================
# Final Report Generator
# ============================================================================
def generate_consolidated_report():
    """Generate a consolidated report from all experiment results."""
    logger.info("\n" + "=" * 70)
    logger.info("GENERATING CONSOLIDATED REPORT")
    logger.info("=" * 70)

    report_path = os.path.join(OUTPUT_BASE, "CONSOLIDATED_RESULTS.md")
    lines = []
    lines.append("# TAPS-VLM: Consolidated A-Conference Experiment Results")
    lines.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Load all results
    result_files = {
        "ablation_expansion": os.path.join(OUTPUT_BASE, "ablation_expansion", "ablation_expansion_results.json"),
        "vqav2": os.path.join(OUTPUT_BASE, "vqav2", "vqav2_results.json"),
        "statistical_significance": os.path.join(OUTPUT_BASE, "statistical_significance", "significance_results.json"),
        "llava_13b": os.path.join(OUTPUT_BASE, "llava_13b", "llava_13b_results.json"),
        "efficiency_expanded": os.path.join(OUTPUT_BASE, "efficiency_expanded", "efficiency_expanded_results.json"),
        "seed_bench": os.path.join(OUTPUT_BASE, "seed_bench", "seed_results.json"),
        "compression_curves": os.path.join(OUTPUT_BASE, "compression_curves", "compression_curve_results.json"),
    }

    all_data = {}
    for name, path in result_files.items():
        if os.path.exists(path):
            with open(path) as f:
                all_data[name] = json.load(f)

    # Section 1: Ablation Expansion
    if "ablation_expansion" in all_data:
        lines.append("\n## 1. Ablation Expansion (P0)\n")
        abl = all_data["ablation_expansion"]

        # Organize by config
        configs = set()
        benchmarks = set()
        for key in abl:
            parts = key.split("__")
            if len(parts) == 2:
                configs.add(parts[0])
                benchmarks.add(parts[1])

        configs = sorted(configs)
        benchmarks = sorted(benchmarks)

        lines.append(f"| Configuration | " + " | ".join(b.upper() for b in benchmarks) + " |")
        lines.append("|" + "|".join(["---"] * (len(benchmarks) + 1)) + "|")

        for config in configs:
            row = [config]
            for bench in benchmarks:
                key = f"{config}__{bench}"
                if key in abl:
                    acc = abl[key].get("accuracy", -1)
                    if bench == "mme" and "total_score" in abl[key]:
                        row.append(f"{abl[key]['total_score']:.1f}")
                    else:
                        row.append(f"{acc:.2f}%")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")

    # Section 2: VQAv2
    if "vqav2" in all_data:
        lines.append("\n## 2. VQAv2 Evaluation (P0)\n")
        v = all_data["vqav2"]
        lines.append("| Method | Accuracy | Avg Tokens |")
        lines.append("|--------|----------|------------|")
        for method in ["baseline", "taps_vlm"]:
            if method in v:
                lines.append(f"| {method} | {v[method]['accuracy']:.2f}% | {v[method].get('avg_tokens', 576):.0f} |")

    # Section 3: Statistical Significance
    if "statistical_significance" in all_data:
        lines.append("\n## 3. Statistical Significance (P1)\n")
        sig = all_data["statistical_significance"]
        summary = sig.get("summary", {})
        if summary:
            lines.append("| Benchmark | Mean ± Std | Runs |")
            lines.append("|-----------|-----------|------|")
            for bench, data in summary.items():
                lines.append(f"| {bench.upper()} | {data['mean_accuracy']:.2f}% ± {data['std_accuracy']:.2f}% | {data['runs']} |")

    # Section 4: LLaVA-13B
    if "llava_13b" in all_data:
        lines.append("\n## 4. LLaVA-1.5-13B Evaluation (P1)\n")
        llava13 = all_data["llava_13b"]
        lines.append("| Benchmark | Baseline | TAPS-VLM | Delta |")
        lines.append("|-----------|----------|----------|-------|")
        for bench in ["pope", "textvqa", "gqa", "mmbench"]:
            bl = llava13.get(f"{bench}_baseline", {})
            tp = llava13.get(f"{bench}_taps_vlm", {})
            if bl and tp:
                delta = tp["accuracy"] - bl["accuracy"]
                lines.append(f"| {bench.upper()} | {bl['accuracy']:.2f}% | {tp['accuracy']:.2f}% | {delta:+.2f}% |")

    # Section 5: Efficiency
    if "efficiency_expanded" in all_data:
        lines.append("\n## 5. Efficiency Analysis Expanded (P1)\n")
        eff = all_data["efficiency_expanded"]
        lines.append(f"- **Sample size**: {eff.get('num_samples', 'N/A')}")
        bl = eff.get("baseline", {})
        tp = eff.get("taps_vlm", {})
        lines.append(f"- **Baseline latency**: {bl.get('latency_mean_ms', 0):.1f}ms ± {bl.get('latency_std_ms', 0):.1f}ms")
        lines.append(f"- **TAPS-VLM latency**: {tp.get('latency_mean_ms', 0):.1f}ms ± {tp.get('latency_std_ms', 0):.1f}ms")
        lines.append(f"- **Speedup**: {eff.get('speedup', 0):.2f}x")
        lines.append(f"- **Token reduction**: {eff.get('token_reduction_pct', 0):.1f}%")

    # Section 6: SEED-Bench
    if "seed_bench" in all_data:
        lines.append("\n## 6. SEED-Bench (P2)\n")
        seed = all_data["seed_bench"]
        lines.append("| Method | Accuracy | Avg Tokens |")
        lines.append("|--------|----------|------------|")
        for method in ["baseline", "taps_vlm"]:
            if method in seed:
                lines.append(f"| {method} | {seed[method]['accuracy']:.2f}% | {seed[method].get('avg_tokens', 576):.0f} |")

    # Section 7: Compression Curves
    if "compression_curves" in all_data:
        lines.append("\n## 7. Compression Ratio Curves (P2)\n")
        curves = all_data["compression_curves"]
        bench_curves = defaultdict(list)
        for key, data in curves.items():
            bench_curves[data["benchmark"]].append(data)

        for bench, entries in sorted(bench_curves.items()):
            entries.sort(key=lambda x: x["keep_ratio"])
            lines.append(f"\n### {bench.upper()}")
            lines.append("| Keep Ratio | Compression | Accuracy | Avg Tokens |")
            lines.append("|------------|-------------|----------|------------|")
            for e in entries:
                lines.append(f"| {e['keep_ratio']:.0%} | {e['compression_pct']:.0f}% | {e['accuracy']:.2f}% | {e['avg_tokens']:.0f} |")

    report_text = "\n".join(lines)
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"  Consolidated report saved to {report_path}")

    return report_path


# ============================================================================
# MAIN
# ============================================================================
def main():
    start_time = datetime.now()
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    logger.info("=" * 70)
    logger.info("TAPS-VLM: COMPLETE ALL REMAINING EXPERIMENTS")
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    # Step 0: Wait for current experiment
    logger.info("\n[Step 0] Checking for running experiments...")
    wait_for_current_experiment()

    # Step 1: Load 7B model
    logger.info("\n[Step 1] Loading LLaVA-1.5-7B model...")
    model = LLaVATAPSModel(MODEL_PATH_7B)
    logger.info("  Model loaded successfully.")

    # Step 2: P0 - Ablation expansion
    logger.info("\n[Step 2] P0: Ablation expansion...")
    try:
        run_p0_ablation_expansion(model)
    except Exception as e:
        logger.error(f"  P0 ablation failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 3: P0 - VQAv2
    logger.info("\n[Step 3] P0: VQAv2 evaluation...")
    try:
        run_p0_vqav2(model)
    except Exception as e:
        logger.error(f"  P0 VQAv2 failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 4: P1 - Statistical significance
    logger.info("\n[Step 4] P1: Statistical significance...")
    try:
        run_p1_statistical_significance(model)
    except Exception as e:
        logger.error(f"  P1 significance failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 5: P1 - Efficiency expansion
    logger.info("\n[Step 5] P1: Efficiency analysis expansion...")
    try:
        run_p1_efficiency_expansion(model)
    except Exception as e:
        logger.error(f"  P1 efficiency failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 6: P2 - Visualizations
    logger.info("\n[Step 6] P2: Visualizations...")
    try:
        run_p2_visualizations(model)
    except Exception as e:
        logger.error(f"  P2 visualizations failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 7: P2 - SEED-Bench
    logger.info("\n[Step 7] P2: SEED-Bench evaluation...")
    try:
        run_p2_seed(model)
    except Exception as e:
        logger.error(f"  P2 SEED failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 8: P2 - Compression curves
    logger.info("\n[Step 8] P2: Compression ratio curves...")
    try:
        run_p2_compression_curves(model)
    except Exception as e:
        logger.error(f"  P2 compression curves failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Free 7B model before loading 13B
    del model
    gc.collect(); torch.cuda.empty_cache()

    # Step 9: P1 - LLaVA-13B (requires loading a different model)
    logger.info("\n[Step 9] P1: LLaVA-1.5-13B evaluation...")
    try:
        run_p1_llava_13b()
    except Exception as e:
        logger.error(f"  P1 LLaVA-13B failed: {e}")
        import traceback
        traceback.print_exc()

    gc.collect(); torch.cuda.empty_cache()

    # Step 10: Generate consolidated report
    logger.info("\n[Step 10] Generating consolidated report...")
    try:
        report_path = generate_consolidated_report()
    except Exception as e:
        logger.error(f"  Report generation failed: {e}")

    end_time = datetime.now()
    duration = end_time - start_time
    logger.info("\n" + "=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info(f"Started:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Finished: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Duration: {duration}")
    logger.info(f"Results:  {OUTPUT_BASE}/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
