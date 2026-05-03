"""
TAPS-VLM Evaluator

Evaluates TAPS-VLM on various VQA benchmarks and computes compression statistics.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, List, Any
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class TAPSVLMEvaluator:
    """
    Evaluator for TAPS-VLM.

    Supports:
    - Multiple benchmark evaluation
    - Compression statistics tracking
    - Per-task-type analysis (for Innovation 1 validation)
    - Relative accuracy computation
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device = None,
        output_dir: str = "./experiments/results",
        baseline_results: Optional[Dict[str, float]] = None,
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = output_dir
        self.baseline_results = baseline_results or {}

        os.makedirs(output_dir, exist_ok=True)

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        benchmark_name: str,
        metric_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation on a benchmark.

        Args:
            dataloader: Evaluation dataloader
            benchmark_name: Name of the benchmark
            metric_fn: Custom metric function

        Returns:
            Dictionary with evaluation results
        """
        self.model.eval()
        self.model.to(self.device)

        all_predictions = []
        all_targets = []
        compression_stats = {
            "keep_ratios": [],
            "merge_ratios": [],
            "prune_ratios": [],
            "num_kept_tokens": [],
            "complexity_scores": [],
        }

        logger.info(f"Evaluating on {benchmark_name}...")

        for batch in tqdm(dataloader, desc=f"Eval {benchmark_name}"):
            batch = self._to_device(batch)

            # Forward pass
            outputs = self.model(**batch)

            # Collect predictions
            if "logits" in outputs:
                preds = outputs["logits"].argmax(dim=-1)
                all_predictions.extend(preds.cpu().tolist())

            # Collect targets
            if "answers" in batch:
                all_targets.extend(batch["answers"])

            # Collect compression stats
            if "keep_ratio" in outputs:
                compression_stats["keep_ratios"].extend(
                    outputs["keep_ratio"].cpu().tolist()
                )
                compression_stats["merge_ratios"].extend(
                    outputs["merge_ratio"].cpu().tolist()
                )
                compression_stats["prune_ratios"].extend(
                    outputs["prune_ratio"].cpu().tolist()
                )
            if "num_kept" in outputs:
                compression_stats["num_kept_tokens"].extend(
                    outputs["num_kept"].cpu().tolist()
                )
            if "complexity" in outputs:
                compression_stats["complexity_scores"].extend(
                    outputs["complexity"].cpu().tolist()
                )

        # Compute metrics
        results = {"benchmark": benchmark_name}

        if metric_fn is not None:
            metrics = metric_fn(all_predictions, all_targets)
            results.update(metrics)

        # Compute compression stats
        if compression_stats["keep_ratios"]:
            import numpy as np
            results["compression"] = {
                "avg_keep_ratio": float(np.mean(compression_stats["keep_ratios"])),
                "avg_merge_ratio": float(np.mean(compression_stats["merge_ratios"])),
                "avg_prune_ratio": float(np.mean(compression_stats["prune_ratios"])),
                "avg_kept_tokens": float(np.mean(compression_stats["num_kept_tokens"])),
                "avg_complexity": float(np.mean(compression_stats["complexity_scores"])) if compression_stats["complexity_scores"] else None,
            }

        # Compute relative accuracy
        if benchmark_name in self.baseline_results and "accuracy" in results:
            baseline_acc = self.baseline_results[benchmark_name]
            results["relative_accuracy"] = results["accuracy"] / baseline_acc * 100

        # Save results
        self._save_results(results, benchmark_name)

        return results

    def evaluate_per_task_type(
        self,
        dataloader: DataLoader,
        benchmark_name: str,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate with per-task-type breakdown.

        Useful for validating Innovation 1 (TCP):
        - Fine-grained tasks should show larger improvement
        - Coarse-grained tasks should maintain similar performance
        """
        self.model.eval()
        self.model.to(self.device)

        # Group results by task type
        task_results = {}

        for batch in tqdm(dataloader, desc=f"Task-type eval {benchmark_name}"):
            batch = self._to_device(batch)
            outputs = self.model(**batch)

            # Group by task type
            task_types = batch.get("task_types", ["unknown"] * len(batch["questions"]))
            complexities = outputs.get("complexity", torch.zeros(len(task_types)))

            for i, task_type in enumerate(task_types):
                if task_type not in task_results:
                    task_results[task_type] = {
                        "correct": 0,
                        "total": 0,
                        "complexities": [],
                        "keep_ratios": [],
                    }

                task_results[task_type]["total"] += 1
                task_results[task_type]["complexities"].append(
                    complexities[i].item() if torch.is_tensor(complexities) else complexities
                )

                if "keep_ratio" in outputs:
                    task_results[task_type]["keep_ratios"].append(
                        outputs["keep_ratio"][i].item()
                    )

        # Compute per-type metrics
        import numpy as np
        summary = {}
        for task_type, data in task_results.items():
            summary[task_type] = {
                "total_samples": data["total"],
                "avg_complexity": float(np.mean(data["complexities"])),
                "avg_keep_ratio": float(np.mean(data["keep_ratios"])) if data["keep_ratios"] else None,
            }

        return summary

    def compute_efficiency_metrics(
        self,
        dataloader: DataLoader,
        num_samples: int = 100,
    ) -> Dict[str, float]:
        """
        Compute efficiency metrics (FLOPs, latency, memory).

        Metrics:
        1. RelAcc = Acc_compressed / Acc_original × 100%
        2. Average retained token count
        3. Speedup ratio
        4. Memory reduction
        """
        import time

        self.model.eval()
        self.model.to(self.device)

        latencies = []
        memory_usage = []

        for i, batch in enumerate(dataloader):
            if i >= num_samples:
                break

            batch = self._to_device(batch)

            # Measure latency
            torch.cuda.synchronize()
            start = time.perf_counter()

            outputs = self.model(**batch)

            torch.cuda.synchronize()
            end = time.perf_counter()

            latencies.append(end - start)

            # Measure memory
            if torch.cuda.is_available():
                memory_usage.append(torch.cuda.max_memory_allocated() / 1e9)
                torch.cuda.reset_peak_memory_stats()

        import numpy as np
        results = {
            "avg_latency_ms": float(np.mean(latencies) * 1000),
            "p50_latency_ms": float(np.percentile(latencies, 50) * 1000),
            "p99_latency_ms": float(np.percentile(latencies, 99) * 1000),
        }

        if memory_usage:
            results["avg_memory_gb"] = float(np.mean(memory_usage))
            results["peak_memory_gb"] = float(np.max(memory_usage))

        return results

    def _to_device(self, batch: Dict) -> Dict:
        """Move batch to device."""
        result = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            else:
                result[k] = v
        return result

    def _save_results(self, results: Dict, benchmark_name: str):
        """Save evaluation results."""
        save_path = os.path.join(self.output_dir, f"{benchmark_name}_results.json")

        # Convert tensors for JSON serialization
        def convert(obj):
            if isinstance(obj, torch.Tensor):
                return obj.tolist()
            if isinstance(obj, float):
                return round(obj, 4)
            return obj

        serializable = json.loads(json.dumps(results, default=convert))

        with open(save_path, "w") as f:
            json.dump(serializable, f, indent=2)

        logger.info(f"Results saved to {save_path}")
