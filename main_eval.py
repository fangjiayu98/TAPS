"""
TAPS-VLM Main Evaluation Entry Point

Usage:
    python main_eval.py --config configs/base.yaml --checkpoint path/to/checkpoint
    python main_eval.py --benchmarks gqa,textvqa,pope --checkpoint path/to/checkpoint
"""

import os
import sys
import argparse
import yaml
import torch
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import TAPS_VLM
from src.eval.benchmark_runner import BenchmarkRunner
from src.eval.evaluator import TAPSVLMEvaluator
from src.utils.logger import setup_logger
from src.utils.checkpoint import load_checkpoint
from src.utils.misc import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="TAPS-VLM Evaluation")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path")
    parser.add_argument("--benchmarks", type=str, default="gqa,textvqa,pope,mmbench")
    parser.add_argument("--output_dir", type=str, default="./experiments/results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--ablation_mode", type=str, default=None,
                        choices=["modules", "tcp", "merge_ratio", None])
    return parser.parse_args()


def main():
    args = parse_args()

    # Setup
    logger = setup_logger(
        name="taps_vlm_eval",
        output_dir=args.output_dir,
    )
    set_seed(42)

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Build model
    logger.info("Building model...")
    from main_train import build_model_config
    model_config = build_model_config(cfg)

    try:
        model = TAPS_VLM.from_pretrained(
            base_model_name=model_config.base_model_name,
            config=model_config,
        )
    except Exception as e:
        logger.warning(f"Pretrained load failed: {e}. Using placeholder.")
        model = TAPS_VLM(config=model_config)

    # Load checkpoint
    if args.checkpoint and os.path.exists(args.checkpoint):
        load_checkpoint(model, args.checkpoint)
        logger.info(f"Loaded checkpoint: {args.checkpoint}")

    # Parse benchmarks
    benchmarks = [b.strip() for b in args.benchmarks.split(",")]

    # Run evaluation
    runner = BenchmarkRunner(
        model=model,
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )

    if args.ablation_mode == "modules":
        # Run module ablation
        ablation_configs = cfg.get("ablation_configs", {})
        results = runner.run_ablation_study(
            ablation_configs=ablation_configs,
            benchmark=benchmarks[0],
        )
    else:
        # Standard evaluation
        results = runner.run_all_benchmarks(benchmarks=benchmarks)

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
