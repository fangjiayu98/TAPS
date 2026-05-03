"""
SOTA Comparison Evaluation for TAPS-VLM Paper.

Compares TAPS-VLM against FastV, SparseVLM-style, and fixed-ratio baselines
using the same progressive pruning framework for fairness.

Methods:
  1. Baseline (no pruning)
  2. FastV-style: single-layer pruning at layer 2, keep 50%
  3. SparseVLM-style: 3-stage progressive (layers 2,8,16), fixed budgets
  4. Fixed-ratio: uniform pruning at our layers, same overall compression as TAPS-VLM
  5. TAPS-VLM (Ours): task-adaptive progressive pruning

All methods use the same underlying model and attention-based importance scoring.
"""

import os
import sys
import json
import time
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
from typing import Dict, Optional, List, Any
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.qwen2vl_taps_integration import Qwen2VLTAPSModel
from src.models.llava_taps_integration import keyword_predict_complexity, complexity_to_schedule

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Import evaluation functions and data loading from run_full_experiments
from run_full_experiments import (
    evaluate_pope_full,
    evaluate_textvqa_full,
    evaluate_gqa,
    evaluate_mmbench,
    evaluate_scienceqa,
    evaluate_mme,
    load_datasets,
    EVAL_DISPATCH,
)


# ---------------------------------------------------------------------------
# Wrapper models that simulate different pruning strategies
# ---------------------------------------------------------------------------

class FastVStyleModel:
    """Simulates FastV: single-shot pruning at layer K, keep R% visual tokens.

    FastV [ECCV 2024]: prune at layer 2, keep 50% based on text-to-visual attention.
    We implement this using our progressive framework with a single pruning layer.
    """

    def __init__(self, base_model: Qwen2VLTAPSModel, prune_layer: int = 2, keep_ratio: float = 0.5):
        self.base = base_model
        self.prune_layer = prune_layer
        self.keep_ratio = keep_ratio

    def generate_baseline(self, image, prompt, max_new_tokens=128):
        return self.base.generate_baseline(image, prompt, max_new_tokens)

    def generate_with_compression(self, image, prompt, max_new_tokens=128, **kwargs):
        """Override to use FastV-style single-layer pruning."""
        inputs = self.base._prepare_inputs(image, prompt)
        v_start, v_end, actual_num_visual = self.base._find_visual_range(inputs["input_ids"])

        if actual_num_visual == 0:
            answer = self.base.generate_baseline(image, prompt, max_new_tokens)
            return {"answer": answer, "kept_tokens": 0, "total_tokens": 0,
                    "compression_ratio": 0.0, "method": "fastv_fallback"}

        # FastV schedule: single pruning at prune_layer
        keep_count = max(1, int(actual_num_visual * self.keep_ratio))
        schedule = {self.prune_layer: keep_count}

        inputs_embeds, position_ids_3d = self.base._get_inputs_embeds_and_position_ids(inputs)
        attention_mask = torch.ones(
            inputs_embeds.shape[0], inputs_embeds.shape[1],
            device=self.base.device, dtype=torch.long,
        )

        past_kv, hidden, pos_out, stats = self.base.pruner.prefill(
            self.base.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
            position_ids=position_ids_3d,
        )

        eos_token_id = self.base.processor.tokenizer.eos_token_id or 151645
        generated_ids = self.base.pruner.generate(
            self.base.model, past_kv, hidden, pos_out,
            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        )
        answer = self.base.processor.tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        ).strip()

        return {
            "answer": answer,
            "kept_tokens": keep_count,
            "total_tokens": actual_num_visual,
            "compression_ratio": 1.0 - keep_count / actual_num_visual,
            "method": "fastv",
        }


class SparseVLMStyleModel:
    """Simulates SparseVLM: 3-stage progressive pruning at layers 2, 8, 16.

    Uses fixed token budgets at each stage (no task-adaptivity).
    """

    def __init__(self, base_model: Qwen2VLTAPSModel,
                 prune_layers: List[int] = None,
                 keep_ratios: List[float] = None):
        self.base = base_model
        # Default: adapted for Qwen2-VL 28 layers
        self.prune_layers = prune_layers or [2, 10, 20]
        self.keep_ratios = keep_ratios or [0.6, 0.4, 0.25]

    def generate_baseline(self, image, prompt, max_new_tokens=128):
        return self.base.generate_baseline(image, prompt, max_new_tokens)

    def generate_with_compression(self, image, prompt, max_new_tokens=128, **kwargs):
        inputs = self.base._prepare_inputs(image, prompt)
        v_start, v_end, actual_num_visual = self.base._find_visual_range(inputs["input_ids"])

        if actual_num_visual == 0:
            answer = self.base.generate_baseline(image, prompt, max_new_tokens)
            return {"answer": answer, "kept_tokens": 0, "total_tokens": 0,
                    "compression_ratio": 0.0, "method": "sparsevlm_fallback"}

        # SparseVLM schedule: fixed budgets at each stage
        schedule = {}
        remaining = actual_num_visual
        for layer, ratio in zip(self.prune_layers, self.keep_ratios):
            keep = max(1, int(actual_num_visual * ratio))
            schedule[layer] = keep
            remaining = keep

        inputs_embeds, position_ids_3d = self.base._get_inputs_embeds_and_position_ids(inputs)
        attention_mask = torch.ones(
            inputs_embeds.shape[0], inputs_embeds.shape[1],
            device=self.base.device, dtype=torch.long,
        )

        past_kv, hidden, pos_out, stats = self.base.pruner.prefill(
            self.base.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
            position_ids=position_ids_3d,
        )

        eos_token_id = self.base.processor.tokenizer.eos_token_id or 151645
        generated_ids = self.base.pruner.generate(
            self.base.model, past_kv, hidden, pos_out,
            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        )
        answer = self.base.processor.tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        ).strip()

        final_keep = list(schedule.values())[-1]
        return {
            "answer": answer,
            "kept_tokens": final_keep,
            "total_tokens": actual_num_visual,
            "compression_ratio": 1.0 - final_keep / actual_num_visual,
            "method": "sparsevlm",
        }


class FixedRatioModel:
    """Fixed-ratio pruning at TAPS-VLM's layers but without task-adaptivity.

    Uses constant compression ratio regardless of task complexity.
    This is the key ablation: shows value of task-adaptive component.
    """

    def __init__(self, base_model: Qwen2VLTAPSModel, keep_ratio: float = 0.35):
        self.base = base_model
        self.keep_ratio = keep_ratio

    def generate_baseline(self, image, prompt, max_new_tokens=128):
        return self.base.generate_baseline(image, prompt, max_new_tokens)

    def generate_with_compression(self, image, prompt, max_new_tokens=128, **kwargs):
        inputs = self.base._prepare_inputs(image, prompt)
        v_start, v_end, actual_num_visual = self.base._find_visual_range(inputs["input_ids"])

        if actual_num_visual == 0:
            answer = self.base.generate_baseline(image, prompt, max_new_tokens)
            return {"answer": answer, "kept_tokens": 0, "total_tokens": 0,
                    "compression_ratio": 0.0, "method": "fixed_ratio_fallback"}

        # Fixed schedule using TAPS-VLM's layers but constant ratio
        keep_count = max(1, int(actual_num_visual * self.keep_ratio))
        # Use same layers as TAPS-VLM
        layers = self.base.pruner.pruning_layers
        schedule = {}
        remaining = actual_num_visual
        for i, layer in enumerate(layers):
            # Linear interpolation from full to keep_count
            frac = (i + 1) / len(layers)
            target = int(actual_num_visual * (1 - frac * (1 - self.keep_ratio)))
            target = max(1, min(remaining, target))
            schedule[layer] = target
            remaining = target

        inputs_embeds, position_ids_3d = self.base._get_inputs_embeds_and_position_ids(inputs)
        attention_mask = torch.ones(
            inputs_embeds.shape[0], inputs_embeds.shape[1],
            device=self.base.device, dtype=torch.long,
        )

        past_kv, hidden, pos_out, stats = self.base.pruner.prefill(
            self.base.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
            position_ids=position_ids_3d,
        )

        eos_token_id = self.base.processor.tokenizer.eos_token_id or 151645
        generated_ids = self.base.pruner.generate(
            self.base.model, past_kv, hidden, pos_out,
            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        )
        answer = self.base.processor.tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        ).strip()

        final_keep = list(schedule.values())[-1]
        return {
            "answer": answer,
            "kept_tokens": final_keep,
            "total_tokens": actual_num_visual,
            "compression_ratio": 1.0 - final_keep / actual_num_visual,
            "method": "fixed_ratio",
        }


class SingleLayerPruneModel:
    """Ablation: single-layer pruning (w/o progressive)."""

    def __init__(self, base_model: Qwen2VLTAPSModel, prune_layer: int = 24, keep_ratio: float = 0.35):
        self.base = base_model
        self.prune_layer = prune_layer
        self.keep_ratio = keep_ratio

    def generate_baseline(self, image, prompt, max_new_tokens=128):
        return self.base.generate_baseline(image, prompt, max_new_tokens)

    def generate_with_compression(self, image, prompt, max_new_tokens=128, **kwargs):
        inputs = self.base._prepare_inputs(image, prompt)
        v_start, v_end, actual_num_visual = self.base._find_visual_range(inputs["input_ids"])
        if actual_num_visual == 0:
            return {"answer": self.base.generate_baseline(image, prompt, max_new_tokens),
                    "kept_tokens": 0, "total_tokens": 0, "compression_ratio": 0, "method": "single_layer"}

        keep = max(1, int(actual_num_visual * self.keep_ratio))
        schedule = {self.prune_layer: keep}

        inputs_embeds, pos3d = self.base._get_inputs_embeds_and_position_ids(inputs)
        attn_mask = torch.ones(inputs_embeds.shape[:2], device=self.base.device, dtype=torch.long)
        past_kv, hidden, pos_out, stats = self.base.pruner.prefill(
            self.base.model, inputs_embeds, v_start, v_end, schedule, attn_mask, position_ids=pos3d)

        eos = self.base.processor.tokenizer.eos_token_id or 151645
        gen = self.base.pruner.generate(self.base.model, past_kv, hidden, pos_out,
                                         max_new_tokens=max_new_tokens, eos_token_id=eos)
        answer = self.base.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return {"answer": answer, "kept_tokens": keep, "total_tokens": actual_num_visual,
                "compression_ratio": 1 - keep / actual_num_visual, "method": "single_layer"}


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_method(model, eval_fn, samples, method_key, desc):
    """Run evaluation for a single method."""
    if method_key == "baseline":
        return eval_fn(model, samples, "none", desc)
    else:
        return eval_fn(model, samples, "taps_vlm", desc)


def run_sota_comparison(args):
    """Run full SOTA comparison."""
    os.makedirs(args.output_dir, exist_ok=True)

    fh = logging.FileHandler(os.path.join(args.output_dir, "sota_comparison.log"))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    logger.info(f"Starting SOTA Comparison at {datetime.now()}")
    logger.info(f"Model: {args.model_path}")

    # Load base TAPS-VLM model
    logger.info("Loading Qwen2-VL + TAPS-VLM model...")
    base_model = Qwen2VLTAPSModel(
        model_path=args.model_path,
        device="cuda", dtype=torch.float16,
        method="taps_vlm",
        pruning_layers=[16, 24],
        enable_selective_merge=False,
    )

    # Create comparison models
    methods = {
        "baseline": base_model,  # No compression
        "fastv_k2_r50": FastVStyleModel(base_model, prune_layer=2, keep_ratio=0.5),
        "fastv_k2_r35": FastVStyleModel(base_model, prune_layer=2, keep_ratio=0.35),
        "sparsevlm_3stage": SparseVLMStyleModel(base_model),
        "fixed_ratio_35": FixedRatioModel(base_model, keep_ratio=0.35),
        "taps_vlm": base_model,  # Our method
    }

    method_names = {
        "baseline": "No Pruning",
        "fastv_k2_r50": "FastV (K=2, R=50%)",
        "fastv_k2_r35": "FastV (K=2, R=35%)",
        "sparsevlm_3stage": "SparseVLM-style (3-stage)",
        "fixed_ratio_35": "Fixed-Ratio (35%)",
        "taps_vlm": "TAPS-VLM (Ours)",
    }

    # Load datasets
    logger.info("Loading datasets...")
    datasets = load_datasets(args.data_dir, args.max_samples)

    if args.benchmarks:
        datasets = {k: v for k, v in datasets.items() if k in args.benchmarks}
    logger.info(f"Benchmarks: {list(datasets.keys())}")

    # Run evaluation
    all_results = {}

    for ds_name, samples in datasets.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating {ds_name.upper()} ({len(samples)} samples)")
        logger.info(f"{'='*60}")

        eval_fn = EVAL_DISPATCH.get(ds_name)
        if eval_fn is None:
            logger.warning(f"No eval function for {ds_name}, skipping")
            continue

        all_results[ds_name] = {}

        for method_key, model in methods.items():
            logger.info(f"  Method: {method_names[method_key]}")

            if method_key == "baseline":
                res = eval_fn(model, samples, "none", f"{ds_name}/{method_key}")
            elif method_key == "taps_vlm":
                res = eval_fn(model, samples, "taps_vlm", f"{ds_name}/{method_key}")
            else:
                # Baseline methods need "taps_vlm" eval mode to trigger generate_with_compression
                res = eval_fn(model, samples, "taps_vlm", f"{ds_name}/{method_key}")

            all_results[ds_name][method_key] = res

            # Log result
            if ds_name == "mme":
                logger.info(f"    Score: {res.get('total_score', 0):.1f} "
                           f"(P={res.get('perception_score', 0):.1f}, C={res.get('cognition_score', 0):.1f})")
            elif ds_name == "pope":
                logger.info(f"    Acc: {res.get('accuracy', 0):.1f}% | F1: {res.get('f1', 0):.1f}%")
            else:
                logger.info(f"    Acc: {res.get('accuracy', 0):.1f}%")

        # Save intermediate results
        with open(os.path.join(args.output_dir, "sota_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    # Print summary table
    print_sota_summary(all_results, method_names)

    # Save final results
    with open(os.path.join(args.output_dir, "sota_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"\nResults saved to {args.output_dir}/")
    logger.info(f"Finished at {datetime.now()}")

    return all_results


def print_sota_summary(results, method_names):
    """Print formatted SOTA comparison table."""
    logger.info("\n" + "=" * 80)
    logger.info("SOTA COMPARISON SUMMARY")
    logger.info("=" * 80)

    # Collect all benchmarks and methods
    benchmarks = list(results.keys())
    methods = list(method_names.keys())

    # Header
    header = f"{'Method':<30}"
    for ds in benchmarks:
        if ds == "mme":
            header += f"{'MME':>10}"
        else:
            header += f"{ds.upper():>10}"
    header += f"{'Avg':>10}"
    logger.info(header)
    logger.info("-" * len(header))

    # Rows
    for method_key in methods:
        row = f"{method_names[method_key]:<30}"
        scores = []
        for ds in benchmarks:
            if ds not in results or method_key not in results[ds]:
                row += f"{'N/A':>10}"
                continue
            res = results[ds][method_key]
            if ds == "mme":
                val = res.get("total_score", 0)
                row += f"{val:>10.1f}"
                # Normalize MME to percentage for averaging (out of 2800)
                scores.append(val / 28.0)
            else:
                val = res.get("accuracy", 0)
                row += f"{val:>9.1f}%"
                scores.append(val)

        avg = np.mean(scores) if scores else 0
        row += f"{avg:>9.1f}%"
        logger.info(row)

    # Delta rows (vs baseline)
    if "baseline" in methods:
        logger.info("-" * len(header))
        for method_key in methods:
            if method_key == "baseline":
                continue
            row = f"  Δ {method_names[method_key]:<26}"
            for ds in benchmarks:
                if ds not in results or method_key not in results[ds] or "baseline" not in results[ds]:
                    row += f"{'N/A':>10}"
                    continue
                res = results[ds][method_key]
                base_res = results[ds]["baseline"]
                if ds == "mme":
                    delta = res.get("total_score", 0) - base_res.get("total_score", 0)
                    row += f"{delta:>+10.1f}"
                else:
                    delta = res.get("accuracy", 0) - base_res.get("accuracy", 0)
                    row += f"{delta:>+9.1f}%"
            logger.info(row)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SOTA Comparison Evaluation")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/qwen2-vl-7b")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/sota_comparison")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--benchmarks", type=str, nargs="*", default=None)
    args = parser.parse_args()

    run_sota_comparison(args)


if __name__ == "__main__":
    main()
