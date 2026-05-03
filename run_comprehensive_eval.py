"""
TAPS-VLM Comprehensive Evaluation

Complete evaluation with:
1. Multiple SOTA methods: baseline, FastV, TAPS-VLM, Random, ToMe-style
2. Multiple benchmarks: POPE, TextVQA, MMBench, ScienceQA
3. Different compression ratios
4. Complete ablation study
"""

import os
import sys
import json
import time
import torch
import numpy as np
from datetime import datetime
from PIL import Image
from tqdm import tqdm
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import LLaVATAPSModel, VisualTokenCompressor

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ==================== Dataset Loaders ====================

def load_pope(data_dir: str, max_samples: int = None):
    """Load POPE benchmark."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
    samples = [{"question": item["question"], "answer": item["answer"],
                "image": item["image"], "category": item.get("category", "unknown")}
               for item in ds["test"]]
    if max_samples:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} POPE samples")
    return samples


def load_textvqa(data_dir: str, max_samples: int = None):
    """Load TextVQA benchmark."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir=os.path.join(data_dir, "textvqa"))
    samples = [{"question": item["question"],
                "answers": item["answers"] if isinstance(item.get("answers"), list) else [item.get("answers", "")],
                "image": item["image"]}
               for item in ds]
    if max_samples:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} TextVQA samples")
    return samples


def load_mmbench(data_dir: str, max_samples: int = None):
    """Load MMBench benchmark."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/MMBench", "en", split="dev", cache_dir=os.path.join(data_dir, "mmbench"))
    samples = []
    for item in ds:
        # Build multiple choice question
        options = []
        for opt in ['A', 'B', 'C', 'D']:
            if item.get(opt) and item[opt] != 'nan':
                options.append(f"{opt}. {item[opt]}")
        question = item["question"]
        if item.get("hint") and item["hint"] != "nan":
            question = f"{item['hint']}\n\nQuestion: {question}"
        question += "\n" + "\n".join(options)

        samples.append({
            "question": question,
            "answer": item["answer"],
            "image": item["image"],
            "category": item.get("category", "unknown"),
        })
    if max_samples:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} MMBench samples")
    return samples


def load_scienceqa(data_dir: str, max_samples: int = None):
    """Load ScienceQA benchmark (image subset)."""
    from datasets import load_dataset
    ds = load_dataset("derek-thomas/ScienceQA", split="test", cache_dir=os.path.join(data_dir, "scienceqa"))
    samples = []
    for item in ds:
        if item.get("image") is None:
            continue
        # Build multiple choice
        choices = item.get("choices", [])
        options_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
        question = item["question"] + "\n" + options_text
        answer = chr(65 + item["answer"]) if isinstance(item["answer"], int) else item["answer"]

        samples.append({
            "question": question,
            "answer": answer,
            "image": item["image"],
        })
    if max_samples:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} ScienceQA (image) samples")
    return samples


# ==================== Evaluation Functions ====================

def evaluate_pope(model, samples, method: str) -> Dict:
    """Evaluate on POPE (yes/no questions)."""
    correct = 0
    tp, fp, tn, fn = 0, 0, 0, 0
    total = len(samples)

    for sample in tqdm(samples, desc=f"POPE ({method})"):
        try:
            if method == "none":
                answer = model.generate_baseline(sample["image"], sample["question"], max_new_tokens=10)
            else:
                out = model.generate_with_compression(sample["image"], sample["question"],
                                                       max_new_tokens=10, method=method)
                answer = out["answer"]

            pred = "yes" if "yes" in answer.lower() else "no"
            gt = sample["answer"].lower().strip()

            if pred == gt:
                correct += 1
            if pred == "yes" and gt == "yes": tp += 1
            elif pred == "yes" and gt == "no": fp += 1
            elif pred == "no" and gt == "no": tn += 1
            elif pred == "no" and gt == "yes": fn += 1

        except Exception as e:
            logger.warning(f"Error: {e}")
            continue

    accuracy = correct / max(total, 1) * 100
    precision = tp / max(tp + fp, 1) * 100
    recall = tp / max(tp + fn, 1) * 100
    f1 = 2 * precision * recall / max(precision + recall, 1)

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "total": total, "correct": correct}


def evaluate_textvqa(model, samples, method: str) -> Dict:
    """Evaluate on TextVQA."""
    total_acc = 0.0
    total = len(samples)

    for sample in tqdm(samples, desc=f"TextVQA ({method})"):
        try:
            prompt = f"Answer the question using a single word or phrase. {sample['question']}"

            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=20)
            else:
                out = model.generate_with_compression(sample["image"], prompt,
                                                       max_new_tokens=20, method=method)
                answer = out["answer"]

            # TextVQA accuracy
            pred = answer.lower().strip()
            matches = sum(1 for a in sample["answers"] if pred == a.lower().strip())
            total_acc += min(1.0, matches / 3.0)

        except Exception as e:
            logger.warning(f"Error: {e}")
            continue

    return {"accuracy": total_acc / max(total, 1) * 100, "total": total}


def evaluate_mmbench(model, samples, method: str) -> Dict:
    """Evaluate on MMBench (multiple choice)."""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=f"MMBench ({method})"):
        try:
            prompt = f"{sample['question']}\nAnswer with only the letter (A, B, C, or D)."

            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=10)
            else:
                out = model.generate_with_compression(sample["image"], prompt,
                                                       max_new_tokens=10, method=method)
                answer = out["answer"]

            # Extract letter
            pred = ""
            for char in answer.upper():
                if char in "ABCD":
                    pred = char
                    break

            if pred == sample["answer"].upper():
                correct += 1

        except Exception as e:
            logger.warning(f"Error: {e}")
            continue

    return {"accuracy": correct / max(total, 1) * 100, "total": total, "correct": correct}


def evaluate_scienceqa(model, samples, method: str) -> Dict:
    """Evaluate on ScienceQA (multiple choice)."""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=f"ScienceQA ({method})"):
        try:
            prompt = f"{sample['question']}\nAnswer with only the letter."

            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=10)
            else:
                out = model.generate_with_compression(sample["image"], prompt,
                                                       max_new_tokens=10, method=method)
                answer = out["answer"]

            # Extract letter
            pred = ""
            for char in answer.upper():
                if char in "ABCDE":
                    pred = char
                    break

            if pred == sample["answer"].upper():
                correct += 1

        except Exception as e:
            logger.warning(f"Error: {e}")
            continue

    return {"accuracy": correct / max(total, 1) * 100, "total": total, "correct": correct}


# ==================== Main Evaluation ====================

def run_full_evaluation(model, datasets: Dict, methods: List[str], output_dir: str):
    """Run full evaluation across all datasets and methods."""
    all_results = {method: {} for method in methods}

    evaluators = {
        "pope": evaluate_pope,
        "textvqa": evaluate_textvqa,
        "mmbench": evaluate_mmbench,
        "scienceqa": evaluate_scienceqa,
    }

    for bench_name, samples in datasets.items():
        if not samples:
            continue
        evaluator = evaluators.get(bench_name)
        if not evaluator:
            continue

        for method in methods:
            logger.info(f"\n{'='*50}")
            logger.info(f"Evaluating: {bench_name} / {method}")
            logger.info(f"{'='*50}")

            start = time.time()
            result = evaluator(model, samples, method)
            result["elapsed_seconds"] = time.time() - start

            all_results[method][bench_name] = result
            logger.info(f"  {bench_name}/{method}: {result.get('accuracy', 0):.1f}%")

            # Save incremental
            _save_results(all_results, output_dir)

    return all_results


def run_compression_ratio_study(model, pope_samples: List, output_dir: str):
    """Study effect of different compression ratios."""
    logger.info("\n" + "="*60)
    logger.info("Compression Ratio Study")
    logger.info("="*60)

    # Test different r_min, r_max configurations
    configs = [
        {"name": "light_30%", "r_min": 400, "r_max": 500},      # ~30% compression
        {"name": "moderate_50%", "r_min": 256, "r_max": 384},   # ~50% compression
        {"name": "aggressive_70%", "r_min": 128, "r_max": 256}, # ~70% compression
        {"name": "extreme_85%", "r_min": 64, "r_max": 128},     # ~85% compression
    ]

    results = {}
    original_compute = VisualTokenCompressor.compute_adaptive_budget

    for config in configs:
        logger.info(f"\nTesting: {config['name']}")

        # Monkey-patch the budget function
        def make_budget_fn(r_min, r_max):
            def compute_budget(complexity, num_visual=576, r_min_=r_min, r_max_=r_max, merge_ratio=0.15):
                target = int(r_min_ + complexity * (r_max_ - r_min_))
                target = max(r_min_, min(target, num_visual))
                merge_count = int(target * merge_ratio)
                keep_count = target - merge_count
                prune_count = num_visual - target
                return keep_count, merge_count, prune_count
            return compute_budget

        VisualTokenCompressor.compute_adaptive_budget = staticmethod(
            make_budget_fn(config["r_min"], config["r_max"])
        )

        result = evaluate_pope(model, pope_samples, "taps_vlm")
        result["r_min"] = config["r_min"]
        result["r_max"] = config["r_max"]
        result["avg_compression"] = 1 - (config["r_min"] + config["r_max"]) / 2 / 576
        results[config["name"]] = result

        logger.info(f"  Accuracy: {result['accuracy']:.1f}%, Compression: {result['avg_compression']*100:.0f}%")

    # Restore original function
    VisualTokenCompressor.compute_adaptive_budget = original_compute

    # Save results
    with open(os.path.join(output_dir, "compression_ratio_study.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_complete_ablation(model, pope_samples: List, output_dir: str):
    """Complete ablation study with more samples and configurations."""
    logger.info("\n" + "="*60)
    logger.info("Complete Ablation Study")
    logger.info("="*60)

    configs = {
        "full_taps_vlm": {"tcp": True, "deep_guide": True, "merge": True, "layers": 4},
        "no_tcp_fixed50": {"tcp": False, "deep_guide": True, "merge": True, "layers": 4, "fixed_ratio": 0.5},
        "no_tcp_fixed33": {"tcp": False, "deep_guide": True, "merge": True, "layers": 4, "fixed_ratio": 0.33},
        "no_deep_guide_layer1": {"tcp": True, "deep_guide": False, "merge": True, "layers": 1},
        "no_deep_guide_layer2": {"tcp": True, "deep_guide": False, "merge": True, "layers": 2},
        "no_merge_prune_only": {"tcp": True, "deep_guide": True, "merge": False, "layers": 4},
        "minimal_tcp_only": {"tcp": True, "deep_guide": False, "merge": False, "layers": 1},
        "baseline_no_compress": {"tcp": False, "deep_guide": False, "merge": False, "baseline": True},
    }

    results = {}

    for config_name, config in configs.items():
        logger.info(f"\nAblation: {config_name}")

        correct = 0
        total = len(pope_samples)
        compression_ratios = []

        for sample in tqdm(pope_samples, desc=config_name):
            try:
                if config.get("baseline"):
                    answer = model.generate_baseline(sample["image"], sample["question"], max_new_tokens=10)
                    compression_ratios.append(0.0)
                else:
                    result = _evaluate_with_ablation_config(model, sample, config)
                    answer = result["answer"]
                    compression_ratios.append(result.get("compression_ratio", 0))

                pred = "yes" if "yes" in answer.lower() else "no"
                gt = sample["answer"].lower().strip()
                if pred == gt:
                    correct += 1

            except Exception as e:
                logger.warning(f"Error: {e}")
                continue

        accuracy = correct / max(total, 1) * 100
        avg_compression = np.mean(compression_ratios) * 100 if compression_ratios else 0

        results[config_name] = {
            "accuracy": accuracy,
            "compression": avg_compression,
            "correct": correct,
            "total": total,
            "config": config,
        }

        logger.info(f"  Accuracy: {accuracy:.1f}%, Compression: {avg_compression:.1f}%")

    # Save results
    with open(os.path.join(output_dir, "complete_ablation.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Format table
    _format_ablation_table(results, output_dir)

    return results


def _evaluate_with_ablation_config(model, sample, config):
    """Evaluate single sample with ablation config."""
    inputs = model._prepare_inputs(sample["image"], sample["question"])

    with torch.no_grad():
        outputs = model.model(**inputs, output_attentions=True, output_hidden_states=True, return_dict=True)

    attentions = outputs.attentions
    hidden_states = outputs.hidden_states

    # Find visual tokens
    image_token_id = model.model.config.image_token_index
    img_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
    v_start = img_pos[0].item() if len(img_pos) > 0 else 5
    actual_num_visual = len(img_pos) if len(img_pos) > 0 else 576
    v_end = v_start + actual_num_visual

    # TCP
    if config["tcp"]:
        complexity = model.compressor.predict_complexity(sample["question"])
        keep_count, merge_count, _ = model.compressor.compute_adaptive_budget(complexity, actual_num_visual)
    else:
        fixed_ratio = config.get("fixed_ratio", 0.5)
        keep_count = int(actual_num_visual * fixed_ratio)
        merge_count = 0

    # Deep guide
    importance = model.compressor.compute_importance_from_attention(
        attentions, v_start, v_end,
        use_deep_guide=config["deep_guide"],
        num_layers=config.get("layers", 4)
    )

    # Merge
    if not config["merge"]:
        merge_count = 0

    # Compress
    full_embeds = hidden_states[0]
    visual_embeds = full_embeds[:, v_start:v_end, :]

    method = "taps_vlm" if config["merge"] else "fastv"
    compressed_visual = model.compressor.compress_tokens(visual_embeds, importance, keep_count, merge_count, method)

    # Build inputs
    pre = full_embeds[:, :v_start, :]
    post = full_embeds[:, v_end:, :]
    compressed_embeds = torch.cat([pre, compressed_visual, post], dim=1)

    new_attention_mask = torch.ones(1, compressed_embeds.shape[1], device=model.device, dtype=torch.long)

    gen_outputs = model.model.generate(
        inputs_embeds=compressed_embeds,
        attention_mask=new_attention_mask,
        max_new_tokens=10,
        do_sample=False,
    )

    answer = model.processor.tokenizer.decode(gen_outputs[0], skip_special_tokens=True).strip()
    num_kept = compressed_visual.shape[1]

    return {
        "answer": answer,
        "compression_ratio": 1.0 - num_kept / actual_num_visual,
        "kept_tokens": num_kept,
    }


def _save_results(results: Dict, output_dir: str):
    """Save results to file."""
    os.makedirs(output_dir, exist_ok=True)

    # Save JSON
    save_results = {}
    for method, benchmarks in results.items():
        save_results[method] = {}
        for bench, data in benchmarks.items():
            save_results[method][bench] = {k: v for k, v in data.items() if not callable(v)}

    with open(os.path.join(output_dir, "full_results.json"), "w") as f:
        json.dump(save_results, f, indent=2, default=str)

    # Format table
    _format_results_table(results, output_dir)


def _format_results_table(results: Dict, output_dir: str):
    """Format results as table."""
    lines = []
    lines.append("=" * 90)
    lines.append("TAPS-VLM Comprehensive Evaluation Results")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 90)
    lines.append(f"{'Method':<20} {'POPE':>10} {'TextVQA':>10} {'MMBench':>10} {'ScienceQA':>10} {'Avg':>10}")
    lines.append("-" * 90)

    for method, benchmarks in results.items():
        pope = benchmarks.get("pope", {}).get("accuracy", 0)
        textvqa = benchmarks.get("textvqa", {}).get("accuracy", 0)
        mmbench = benchmarks.get("mmbench", {}).get("accuracy", 0)
        scienceqa = benchmarks.get("scienceqa", {}).get("accuracy", 0)

        scores = [s for s in [pope, textvqa, mmbench, scienceqa] if s > 0]
        avg = np.mean(scores) if scores else 0

        name_map = {
            "none": "Baseline",
            "fastv": "FastV",
            "taps_vlm": "TAPS-VLM (Ours)",
            "random": "Random",
        }
        name = name_map.get(method, method)
        marker = " **" if method == "taps_vlm" else ""

        lines.append(f"{name:<20} {pope:>10.1f} {textvqa:>10.1f} {mmbench:>10.1f} {scienceqa:>10.1f} {avg:>10.1f}{marker}")

    lines.append("=" * 90)

    table = "\n".join(lines)
    print(table)

    with open(os.path.join(output_dir, "results_table.txt"), "w") as f:
        f.write(table)


def _format_ablation_table(results: Dict, output_dir: str):
    """Format ablation results."""
    lines = []
    lines.append("=" * 80)
    lines.append("TAPS-VLM Complete Ablation Study")
    lines.append("=" * 80)
    lines.append(f"{'Configuration':<30} {'Accuracy':>12} {'Compression':>12} {'Δ Baseline':>12}")
    lines.append("-" * 80)

    baseline_acc = results.get("baseline_no_compress", {}).get("accuracy", 0)

    for name, data in results.items():
        acc = data["accuracy"]
        comp = data["compression"]
        delta = acc - baseline_acc
        delta_str = f"+{delta:.1f}" if delta >= 0 else f"{delta:.1f}"

        marker = " **" if name == "full_taps_vlm" else ""
        lines.append(f"{name:<30} {acc:>11.1f}% {comp:>11.1f}% {delta_str:>12}{marker}")

    lines.append("=" * 80)

    table = "\n".join(lines)
    print(table)

    with open(os.path.join(output_dir, "ablation_table.txt"), "w") as f:
        f.write(table)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/comprehensive")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--ablation_samples", type=int, default=500)
    parser.add_argument("--skip_main", action="store_true")
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--skip_compression", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    logger.info("Loading model...")
    model = LLaVATAPSModel(args.model_path)

    # Load datasets
    logger.info("Loading datasets...")
    datasets = {}

    try:
        datasets["pope"] = load_pope(args.data_dir, args.max_samples)
    except Exception as e:
        logger.warning(f"Failed to load POPE: {e}")

    try:
        datasets["textvqa"] = load_textvqa(args.data_dir, args.max_samples)
    except Exception as e:
        logger.warning(f"Failed to load TextVQA: {e}")

    try:
        datasets["mmbench"] = load_mmbench(args.data_dir, args.max_samples)
    except Exception as e:
        logger.warning(f"Failed to load MMBench: {e}")

    try:
        datasets["scienceqa"] = load_scienceqa(args.data_dir, args.max_samples)
    except Exception as e:
        logger.warning(f"Failed to load ScienceQA: {e}")

    # Methods to compare
    methods = ["none", "fastv", "taps_vlm", "random"]

    # Run main evaluation
    if not args.skip_main:
        logger.info("\n" + "="*60)
        logger.info("Running Main Evaluation")
        logger.info("="*60)
        results = run_full_evaluation(model, datasets, methods, args.output_dir)

    # Run compression ratio study
    if not args.skip_compression and "pope" in datasets:
        pope_subset = datasets["pope"][:args.ablation_samples]
        run_compression_ratio_study(model, pope_subset, args.output_dir)

    # Run complete ablation
    if not args.skip_ablation and "pope" in datasets:
        pope_subset = datasets["pope"][:args.ablation_samples]
        run_complete_ablation(model, pope_subset, args.output_dir)

    logger.info(f"\n\nAll results saved to {args.output_dir}/")
    logger.info("Files:")
    logger.info("  - full_results.json")
    logger.info("  - results_table.txt")
    logger.info("  - compression_ratio_study.json")
    logger.info("  - complete_ablation.json")
    logger.info("  - ablation_table.txt")


if __name__ == "__main__":
    main()
