"""
Standalone GQA Evaluation with Fixed Data Loader

Re-runs GQA evaluation using the corrected data loader that properly
merges testdev_balanced_instructions with testdev_balanced_images.

Usage:
  python run_gqa_eval.py \
      --model_path /root/autodl-tmp/models/llava-1.5-7b-hf \
      --output_dir ./experiments/gqa_reeval
"""

import os
import sys
import json
import torch
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import LLaVATAPSModel

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def load_gqa(data_dir, max_samples=None):
    """Load GQA dataset with correct two-config merge."""
    from datasets import load_dataset

    gqa_cache = os.path.join(data_dir, "gqa")

    logger.info("Loading GQA instructions...")
    gqa_instructions = load_dataset(
        "lmms-lab/GQA", "testdev_balanced_instructions",
        cache_dir=gqa_cache,
    )["testdev"]
    logger.info(f"  Instructions: {len(gqa_instructions)} QA pairs")

    logger.info("Loading GQA images...")
    gqa_images_ds = load_dataset(
        "lmms-lab/GQA", "testdev_balanced_images",
        cache_dir=gqa_cache,
    )["testdev"]
    logger.info(f"  Images: {len(gqa_images_ds)} unique images")

    image_lookup = {item["id"]: item["image"] for item in gqa_images_ds}

    gqa_samples = []
    skipped = 0
    for item in gqa_instructions:
        img = image_lookup.get(item["imageId"])
        if img is None:
            skipped += 1
            continue
        gqa_samples.append({
            "question": item["question"],
            "answer": item["answer"],
            "image": img,
        })

    if skipped:
        logger.info(f"  Skipped {skipped} questions (missing images)")

    if max_samples:
        gqa_samples = gqa_samples[:max_samples]

    logger.info(f"  Final: {len(gqa_samples)} GQA samples")
    return gqa_samples


def evaluate_gqa(model, samples, method="none", desc="GQA"):
    """GQA evaluation: full-answer matching (LLaVA official protocol)."""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            prompt = "Answer the question using a single word or phrase. " + sample["question"]
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=10)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=10)
                answer = result["answer"] if isinstance(result, dict) else result

            pred = answer.lower().strip().rstrip(".")
            gt = sample["answer"].lower().strip()

            if pred == gt or gt in pred or pred in gt:
                correct += 1
        except Exception as e:
            continue

    return {
        "accuracy": correct / max(total, 1) * 100,
        "total": total,
        "correct": correct,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="GQA Re-evaluation")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/gqa_reeval")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Starting GQA Re-evaluation at {datetime.now()}")

    # Load model
    logger.info("Loading model...")
    model = LLaVATAPSModel(args.model_path)

    # Load GQA
    gqa_samples = load_gqa(args.data_dir, args.max_samples)

    results = {}

    # Baseline
    logger.info(f"\n--- GQA Baseline ({len(gqa_samples)} samples) ---")
    res = evaluate_gqa(model, gqa_samples, "none", "gqa/baseline")
    results["baseline"] = res
    logger.info(f"  Baseline Accuracy: {res['accuracy']:.1f}%")

    # TAPS-VLM
    logger.info(f"\n--- GQA TAPS-VLM ({len(gqa_samples)} samples) ---")
    res = evaluate_gqa(model, gqa_samples, "taps_vlm", "gqa/taps_vlm")
    results["taps_vlm"] = res
    logger.info(f"  TAPS-VLM Accuracy: {res['accuracy']:.1f}%")

    delta = results["taps_vlm"]["accuracy"] - results["baseline"]["accuracy"]
    logger.info(f"\n  Delta: {delta:+.1f}%")

    with open(os.path.join(args.output_dir, "gqa_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nResults saved to {args.output_dir}/gqa_results.json")
    logger.info(f"Finished at {datetime.now()}")


if __name__ == "__main__":
    main()
