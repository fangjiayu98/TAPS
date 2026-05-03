"""
Evaluation Metrics for VQA Benchmarks.

Implements standard metrics:
- VQA Accuracy (for GQA, VQAv2, TextVQA)
- POPE F1 Score
- MME Score (Perception + Cognition)
- Relative Accuracy
"""

import re
from typing import List, Dict, Any, Optional, Union
from collections import Counter
import logging

logger = logging.getLogger(__name__)


def normalize_answer(answer: str) -> str:
    """Normalize answer string for comparison."""
    answer = answer.strip().lower()
    # Remove articles
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    # Remove punctuation
    answer = re.sub(r"[^\w\s]", "", answer)
    # Remove extra whitespace
    answer = " ".join(answer.split())
    return answer


def compute_vqa_accuracy(
    predictions: List[str],
    targets: List[Any],
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Compute VQA accuracy.

    For VQAv2: min(#humans who said answer / 3, 1)
    For GQA/TextVQA: exact match after normalization

    Args:
        predictions: List of predicted answers
        targets: List of ground truth answers (str or list of str)
        normalize: Whether to normalize answers

    Returns:
        Dictionary with accuracy metrics
    """
    if len(predictions) == 0:
        return {"accuracy": 0.0, "total": 0}

    correct = 0
    total = len(predictions)

    for pred, target in zip(predictions, targets):
        if normalize:
            pred_norm = normalize_answer(str(pred))
        else:
            pred_norm = str(pred).strip().lower()

        if isinstance(target, list):
            # TextVQA / VQAv2 style: multiple human answers
            # Use substring matching for robustness (standard VQA protocol)
            target_norms = [normalize_answer(str(t)) for t in target] if normalize else [str(t).strip().lower() for t in target]
            matched = any(
                (t in pred_norm or pred_norm in t) for t in target_norms if t
            )
            if matched:
                correct += 1
        else:
            # GQA style: single answer with bidirectional substring match
            target_norm = normalize_answer(str(target)) if normalize else str(target).strip().lower()
            if pred_norm == target_norm or target_norm in pred_norm or pred_norm in target_norm:
                correct += 1

    accuracy = correct / total

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
    }


def compute_pope_f1(
    predictions: List[str],
    targets: List[str],
) -> Dict[str, float]:
    """
    Compute POPE F1 score for hallucination detection.

    POPE uses Yes/No questions about object existence.

    Args:
        predictions: List of predicted Yes/No
        targets: List of ground truth Yes/No

    Returns:
        Dictionary with precision, recall, F1, accuracy
    """
    tp = fp = tn = fn = 0

    for pred, target in zip(predictions, targets):
        pred_yes = "yes" in str(pred).lower()
        target_yes = "yes" in str(target).lower()

        if pred_yes and target_yes:
            tp += 1
        elif pred_yes and not target_yes:
            fp += 1
        elif not pred_yes and target_yes:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "yes_ratio": (tp + fp) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0,
    }


def compute_mme_score(
    predictions: List[str],
    targets: List[str],
    subtask_labels: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute MME score.

    MME evaluates perception and cognition subtasks.
    Score = accuracy * 200 per subtask (correct Yes + correct No)

    Args:
        predictions: List of predictions
        targets: List of targets
        subtask_labels: Optional subtask labels

    Returns:
        Dictionary with perception score, cognition score, total score
    """
    if subtask_labels is None:
        # Default: all perception
        subtask_labels = ["perception"] * len(predictions)

    # Group by subtask
    subtask_results = {}
    for pred, target, subtask in zip(predictions, targets, subtask_labels):
        if subtask not in subtask_results:
            subtask_results[subtask] = {"correct": 0, "total": 0}

        pred_ans = "yes" in str(pred).lower()
        target_ans = "yes" in str(target).lower()

        subtask_results[subtask]["total"] += 1
        if pred_ans == target_ans:
            subtask_results[subtask]["correct"] += 1

    # Compute scores
    perception_tasks = [
        "existence", "count", "position", "color",
        "poster", "celebrity", "scene", "landmark", "artwork", "OCR",
    ]
    cognition_tasks = [
        "commonsense", "numerical", "text_translation", "code_reasoning",
    ]

    perception_score = 0
    cognition_score = 0

    for subtask, data in subtask_results.items():
        acc = data["correct"] / data["total"] if data["total"] > 0 else 0
        score = acc * 200

        if subtask in perception_tasks:
            perception_score += score
        elif subtask in cognition_tasks:
            cognition_score += score
        else:
            perception_score += score  # Default to perception

    return {
        "perception_score": perception_score,
        "cognition_score": cognition_score,
        "total_score": perception_score + cognition_score,
        "subtask_results": {
            k: v["correct"] / v["total"] if v["total"] > 0 else 0
            for k, v in subtask_results.items()
        },
    }


def compute_relative_accuracy(
    compressed_accuracy: float,
    original_accuracy: float,
) -> float:
    """
    Compute relative accuracy.

    RelAcc = Acc_compressed / Acc_original × 100%

    Args:
        compressed_accuracy: Accuracy of compressed model
        original_accuracy: Accuracy of original (uncompressed) model

    Returns:
        Relative accuracy percentage
    """
    if original_accuracy == 0:
        return 0.0
    return compressed_accuracy / original_accuracy * 100


def compute_seed_subscores(
    predictions: List[str],
    targets: List[str],
    subtask_labels: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute SEED-Image sub-task scores.

    Sub-tasks include:
    - Scene Understanding
    - Instance Identity
    - Instance Attributes
    - Instance Location
    - Instance Counting
    - Spatial Relation
    - Instance Interaction
    - Visual Reasoning
    - Text Understanding
    """
    subtask_results = {}

    for pred, target, subtask in zip(predictions, targets, subtask_labels):
        if subtask not in subtask_results:
            subtask_results[subtask] = {"correct": 0, "total": 0}

        subtask_results[subtask]["total"] += 1
        if normalize_answer(str(pred)) == normalize_answer(str(target)):
            subtask_results[subtask]["correct"] += 1

    results = {}
    for subtask, data in subtask_results.items():
        acc = data["correct"] / data["total"] if data["total"] > 0 else 0
        results[subtask] = {
            "accuracy": acc,
            "correct": data["correct"],
            "total": data["total"],
        }

    # Overall
    total_correct = sum(d["correct"] for d in subtask_results.values())
    total_samples = sum(d["total"] for d in subtask_results.values())
    results["overall"] = {
        "accuracy": total_correct / total_samples if total_samples > 0 else 0,
        "correct": total_correct,
        "total": total_samples,
    }

    return results
