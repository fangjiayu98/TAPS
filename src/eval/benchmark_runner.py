"""
Benchmark Runner

Runs evaluation across multiple benchmarks with unified reporting.
"""

import os
import json
import torch
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from .evaluator import TAPSVLMEvaluator
from .metrics import (
    compute_vqa_accuracy,
    compute_pope_f1,
    compute_mme_score,
    compute_relative_accuracy,
)
from ..data import build_dataset, build_dataloader

logger = logging.getLogger(__name__)

# Benchmark to metric function mapping
BENCHMARK_METRICS = {
    "gqa": compute_vqa_accuracy,
    "vqav2": compute_vqa_accuracy,
    "textvqa": compute_vqa_accuracy,
    "pope": compute_pope_f1,
    "mme": compute_mme_score,
    "seed": compute_vqa_accuracy,
    "mmbench": compute_vqa_accuracy,
}

# Baseline results for relative accuracy computation (LLaVA-1.5-7B)
LLAVA_15_7B_BASELINES = {
    "gqa": 62.0,
    "vqav2": 78.5,
    "textvqa": 58.2,
    "pope": 85.9,
    "mme_perception": 1510.7,
    "mme_cognition": 316.0,
    "seed": 66.1,
    "mmbench": 64.3,
}


class BenchmarkRunner:
    """
    Runs evaluation across multiple benchmarks.

    Produces a unified report with:
    - Per-benchmark accuracy
    - Relative accuracy vs baseline
    - Compression statistics
    - Per-task-type analysis
    """

    def __init__(
        self,
        model: torch.nn.Module,
        data_root: str = "./data",
        output_dir: str = "./experiments/results",
        baseline_results: Optional[Dict[str, float]] = None,
        batch_size: int = 8,
        num_workers: int = 4,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.data_root = data_root
        self.output_dir = output_dir
        self.baseline_results = baseline_results or LLAVA_15_7B_BASELINES
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.evaluator = TAPSVLMEvaluator(
            model=model,
            device=self.device,
            output_dir=output_dir,
            baseline_results=self.baseline_results,
        )

        os.makedirs(output_dir, exist_ok=True)

    def run_all_benchmarks(
        self,
        benchmarks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation on all specified benchmarks.

        Args:
            benchmarks: List of benchmark names. If None, runs all.

        Returns:
            Comprehensive results dictionary
        """
        if benchmarks is None:
            benchmarks = ["gqa", "vqav2", "textvqa", "pope", "mmbench", "mme", "seed"]

        all_results = {
            "timestamp": datetime.now().isoformat(),
            "benchmarks": {},
            "summary": {},
        }

        for benchmark in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running benchmark: {benchmark}")
            logger.info(f"{'='*60}")

            try:
                result = self._run_single_benchmark(benchmark)
                all_results["benchmarks"][benchmark] = result

                # Log key metric
                key_metric = self._get_key_metric(result, benchmark)
                logger.info(f"{benchmark}: {key_metric}")

            except Exception as e:
                logger.error(f"Failed to run {benchmark}: {e}")
                all_results["benchmarks"][benchmark] = {"error": str(e)}

        # Generate summary
        all_results["summary"] = self._generate_summary(all_results["benchmarks"])

        # Save comprehensive results
        save_path = os.path.join(self.output_dir, "full_evaluation_results.json")
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"\nFull results saved to {save_path}")

        # Print summary table
        self._print_summary_table(all_results["summary"])

        return all_results

    def _run_single_benchmark(self, benchmark: str) -> Dict[str, Any]:
        """Run evaluation on a single benchmark."""
        # Build dataset
        data_path = os.path.join(self.data_root, benchmark)
        dataset = build_dataset(
            dataset_name=benchmark,
            data_root=data_path,
        )

        dataloader = build_dataloader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

        # Get metric function
        metric_fn = BENCHMARK_METRICS.get(benchmark, compute_vqa_accuracy)

        # Run evaluation
        result = self.evaluator.evaluate(
            dataloader=dataloader,
            benchmark_name=benchmark,
            metric_fn=metric_fn,
        )

        return result

    def run_ablation_study(
        self,
        ablation_configs: Dict[str, Dict[str, bool]],
        benchmark: str = "gqa",
    ) -> Dict[str, Any]:
        """
        Run ablation study across different module configurations.

        Args:
            ablation_configs: Dict of config_name -> {use_tcp, use_deep_guide, use_pms}
            benchmark: Benchmark for evaluation

        Returns:
            Ablation results
        """
        results = {}

        for config_name, modules in ablation_configs.items():
            logger.info(f"Ablation: {config_name} | Config: {modules}")

            # Temporarily modify model configuration
            original_config = {
                "use_tcp": self.model.config.use_tcp,
                "use_deep_guide": self.model.config.use_deep_guide,
                "use_pms": self.model.config.use_pms,
            }

            self.model.config.use_tcp = modules.get("use_tcp", True)
            self.model.config.use_deep_guide = modules.get("use_deep_guide", True)
            self.model.config.use_pms = modules.get("use_pms", True)

            # Run evaluation
            result = self._run_single_benchmark(benchmark)
            results[config_name] = result

            # Restore configuration
            for k, v in original_config.items():
                setattr(self.model.config, k, v)

        return results

    def _get_key_metric(self, result: Dict, benchmark: str) -> str:
        """Get the key metric string for a benchmark."""
        if "accuracy" in result:
            return f"Accuracy: {result['accuracy']:.2%}"
        if "f1" in result:
            return f"F1: {result['f1']:.2%}"
        if "total_score" in result:
            return f"Score: {result['total_score']:.1f}"
        return "N/A"

    def _generate_summary(self, benchmark_results: Dict) -> Dict[str, Any]:
        """Generate summary from benchmark results."""
        summary = {
            "accuracy_table": {},
            "relative_accuracy_table": {},
            "compression_table": {},
        }

        for name, result in benchmark_results.items():
            if isinstance(result, dict) and "error" not in result:
                # Accuracy
                acc = result.get("accuracy", result.get("f1", result.get("total_score")))
                if acc is not None:
                    summary["accuracy_table"][name] = acc

                # Relative accuracy
                if name in self.baseline_results and acc is not None:
                    rel_acc = compute_relative_accuracy(acc, self.baseline_results[name])
                    summary["relative_accuracy_table"][name] = rel_acc

                # Compression
                if "compression" in result:
                    summary["compression_table"][name] = result["compression"]

        # Average relative accuracy
        rel_accs = list(summary["relative_accuracy_table"].values())
        if rel_accs:
            summary["avg_relative_accuracy"] = sum(rel_accs) / len(rel_accs)

        return summary

    def _print_summary_table(self, summary: Dict):
        """Print a formatted summary table."""
        logger.info("\n" + "=" * 70)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"{'Benchmark':<15} {'Accuracy':<12} {'RelAcc(%)':<12} {'KeepRatio':<12}")
        logger.info("-" * 70)

        for name in sorted(summary.get("accuracy_table", {}).keys()):
            acc = summary["accuracy_table"].get(name, "N/A")
            rel_acc = summary.get("relative_accuracy_table", {}).get(name, "N/A")
            comp = summary.get("compression_table", {}).get(name, {})
            keep = comp.get("avg_keep_ratio", "N/A")

            acc_str = f"{acc:.4f}" if isinstance(acc, float) else str(acc)
            rel_str = f"{rel_acc:.1f}" if isinstance(rel_acc, float) else str(rel_acc)
            keep_str = f"{keep:.4f}" if isinstance(keep, float) else str(keep)

            logger.info(f"{name:<15} {acc_str:<12} {rel_str:<12} {keep_str:<12}")

        if "avg_relative_accuracy" in summary:
            logger.info("-" * 70)
            logger.info(f"{'Average RelAcc':<15} {'':<12} {summary['avg_relative_accuracy']:.1f}%")
        logger.info("=" * 70)
