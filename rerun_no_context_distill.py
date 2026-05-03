#!/usr/bin/env python3
"""Re-run no_context_distill ablation after fixing the lambda keyword arg bug."""

import json
import os
import sys
import logging
import numpy as np
from tqdm import tqdm

# Setup
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from run_ablation_actual import (
    generate_ablation,
    check_answer,
    max_tokens_for_benchmark,
    load_benchmark,
    ABLATION_CONFIGS,
)
from src.models.llava_taps_integration import LLaVATAPSModel

def main():
    logger.info("Loading model...")
    model = LLaVATAPSModel("./models/llava-hf/llava-1.5-7b-hf")

    logger.info("Loading datasets...")
    benchmarks = {}
    for bench in ["pope", "textvqa"]:
        samples = load_benchmark(bench, max_samples=0)
        benchmarks[bench] = samples
        logger.info(f"  {bench}: {len(samples)} samples")

    # Run just no_context_distill
    config_name = "no_context_distill"
    config = ABLATION_CONFIGS[config_name]
    logger.info(f"\n=== Re-running ablation: {config_name} ===")
    logger.info(f"  Description: {config['description']}")

    config_results = {}
    for bench_name, samples in benchmarks.items():
        correct = 0
        total = 0
        token_counts = []
        max_tok = max_tokens_for_benchmark(bench_name)
        errors = 0

        for s in tqdm(samples, desc=f"{config_name}/{bench_name}"):
            try:
                result = generate_ablation(
                    model, s["image"], s["question"],
                    config=config,
                    max_new_tokens=max_tok,
                )
                if check_answer(result["answer"], s["answer"], bench_name):
                    correct += 1
                total += 1
                token_counts.append(result["kept_tokens"])
            except Exception as e:
                errors += 1
                total += 1
                if errors <= 3:
                    logger.error(f"  Error on sample {total}: {e}")

        acc = correct / max(1, total) * 100
        avg_tok = np.mean(token_counts) if token_counts else 576
        config_results[bench_name] = {
            "accuracy": acc, "total": total, "correct": correct,
            "avg_tokens": float(avg_tok), "errors": errors,
        }
        logger.info(f"  {bench_name}: {acc:.2f}% ({correct}/{total}), avg tokens: {avg_tok:.0f}, errors: {errors}")

    # Update the ablation results file
    output_path = "experiments/ablation_actual/ablation_results.json"
    if os.path.exists(output_path):
        with open(output_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    all_results[config_name] = {"config": config, "benchmarks": config_results}

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"\nResults saved to {output_path}")
    logger.info(f"no_context_distill: pope={config_results['pope']['accuracy']:.1f}%, textvqa={config_results['textvqa']['accuracy']:.1f}%")

if __name__ == "__main__":
    main()
