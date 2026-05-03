"""
TAPS-VLM Ablation Study (for Qwen2-VL).

Ablations:
  1. w/o Task-Adaptive (fixed compression ratio for all tasks)
  2. w/o Progressive (single-layer pruning instead of multi-layer)
  3. Different compression ratios (sensitivity analysis)
  4. Different pruning layer choices

Runs on a representative subset: POPE (1000) + TextVQA (500) + MMBench (500)
"""

import os
import sys
import json
import torch
import numpy as np
from datetime import datetime
from typing import Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.qwen2vl_taps_integration import Qwen2VLTAPSModel
from src.models.llava_taps_integration import complexity_to_schedule

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

from run_full_experiments import (
    evaluate_pope_full, evaluate_textvqa_full, evaluate_mmbench,
    load_datasets, EVAL_DISPATCH,
)
from run_sota_eval import FastVStyleModel, FixedRatioModel, SingleLayerPruneModel


def run_ablation(args):
    os.makedirs(args.output_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(args.output_dir, "ablation.log"))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    logger.info(f"Starting Ablation Study at {datetime.now()}")

    # Load model
    base_model = Qwen2VLTAPSModel(
        model_path=args.model_path, device="cuda", dtype=torch.float16,
        method="taps_vlm", pruning_layers=[16, 24], enable_selective_merge=False,
    )

    # Load datasets (subset)
    max_samples = args.max_samples or 500
    logger.info(f"Loading datasets (max {max_samples} per benchmark)...")
    datasets = load_datasets(args.data_dir, max_samples)
    ablation_benchmarks = ["pope", "textvqa", "mmbench"]
    datasets = {k: v for k, v in datasets.items() if k in ablation_benchmarks}

    all_results = {}

    # =========================================================================
    # Ablation 1: w/o Task-Adaptive (fixed ratio)
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 1: Effect of Task-Adaptive Compression")
    logger.info("=" * 60)

    ablation1_models = {
        "taps_vlm": ("TAPS-VLM (full)", base_model, "taps_vlm"),
        "fixed_25": ("Fixed 25%", FixedRatioModel(base_model, keep_ratio=0.25), "taps_vlm"),
        "fixed_35": ("Fixed 35%", FixedRatioModel(base_model, keep_ratio=0.35), "taps_vlm"),
        "fixed_50": ("Fixed 50%", FixedRatioModel(base_model, keep_ratio=0.50), "taps_vlm"),
    }

    all_results["task_adaptive"] = {}
    for ds_name, samples in datasets.items():
        eval_fn = EVAL_DISPATCH.get(ds_name)
        if not eval_fn:
            continue
        all_results["task_adaptive"][ds_name] = {}
        for key, (name, model, eval_method) in ablation1_models.items():
            res = eval_fn(model, samples, eval_method, f"abl1/{ds_name}/{key}")
            all_results["task_adaptive"][ds_name][key] = res
            logger.info(f"  {name} on {ds_name}: {res.get('accuracy', 0):.1f}%")

    # =========================================================================
    # Ablation 2: w/o Progressive (single-layer vs multi-layer)
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 2: Effect of Progressive Pruning")
    logger.info("=" * 60)

    ablation2_models = {
        "taps_vlm": ("TAPS-VLM (progressive L16+L24)", base_model, "taps_vlm"),
        "single_l16": ("Single-layer (L16)", SingleLayerPruneModel(base_model, prune_layer=16, keep_ratio=0.35), "taps_vlm"),
        "single_l24": ("Single-layer (L24)", SingleLayerPruneModel(base_model, prune_layer=24, keep_ratio=0.35), "taps_vlm"),
        "single_l2": ("Single-layer (L2, FastV-style)", SingleLayerPruneModel(base_model, prune_layer=2, keep_ratio=0.35), "taps_vlm"),
    }

    all_results["progressive"] = {}
    for ds_name, samples in datasets.items():
        eval_fn = EVAL_DISPATCH.get(ds_name)
        if not eval_fn:
            continue
        all_results["progressive"][ds_name] = {}
        for key, (name, model, eval_method) in ablation2_models.items():
            res = eval_fn(model, samples, eval_method, f"abl2/{ds_name}/{key}")
            all_results["progressive"][ds_name][key] = res
            logger.info(f"  {name} on {ds_name}: {res.get('accuracy', 0):.1f}%")

    # =========================================================================
    # Ablation 3: Compression ratio sensitivity
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION 3: Compression Ratio Sensitivity")
    logger.info("=" * 60)

    ratios = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80]
    all_results["ratio_sensitivity"] = {}

    for ds_name in ["pope", "textvqa"]:
        samples = datasets.get(ds_name, [])
        eval_fn = EVAL_DISPATCH.get(ds_name)
        if not eval_fn or not samples:
            continue
        all_results["ratio_sensitivity"][ds_name] = {}
        for ratio in ratios:
            model = FixedRatioModel(base_model, keep_ratio=ratio)
            res = eval_fn(model, samples, "taps_vlm", f"abl3/{ds_name}/r{int(ratio*100)}")
            all_results["ratio_sensitivity"][ds_name][f"keep_{int(ratio*100)}pct"] = res
            logger.info(f"  Keep {ratio*100:.0f}% on {ds_name}: {res.get('accuracy', 0):.1f}%")

    # Save results
    with open(os.path.join(args.output_dir, "ablation_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION SUMMARY")
    logger.info("=" * 60)

    for abl_name, abl_data in all_results.items():
        logger.info(f"\n--- {abl_name} ---")
        for ds, methods in abl_data.items():
            logger.info(f"  {ds}:")
            for method, res in methods.items():
                acc = res.get("accuracy", 0)
                logger.info(f"    {method}: {acc:.1f}%")

    logger.info(f"\nFinished at {datetime.now()}")
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TAPS-VLM Ablation Study")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/qwen2-vl-7b")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/ablation")
    parser.add_argument("--max_samples", type=int, default=500)
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
