"""
TAPS-VLM SOTA Comparison (v2 — Progressive KV-Cache Pruning)

Comprehensive comparison with multiple SOTA visual token compression methods
across 8 benchmarks: POPE, TextVQA, GQA, VQAv2, MMBench, ScienceQA, MME, SEED-Bench.

Supports:
  - Full test sets (--max_samples 0)
  - Progressive TAPS-VLM with real FLOPs reduction
  - Compression rate sweeps (35%, 50%, 65%)
  - Ablation experiments
  - FLOPs computation and reporting
  - Per-method latency (ms/sample) and memory usage
"""

import os
import sys
import json
import time
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    VisualTokenCompressor,
    complexity_to_schedule,
    keyword_predict_complexity,
)

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SOTA Compression Methods
# ---------------------------------------------------------------------------

class SOTAMethods:
    """Implementation of various SOTA visual token compression methods."""

    @staticmethod
    def fastv_compress(image_features, importance, keep_ratio=0.35):
        """FastV (ECCV 2024): Simple top-k attention-based pruning."""
        B, M, d = image_features.shape
        keep_count = max(1, int(M * keep_ratio))
        sorted_indices = importance.argsort(dim=-1, descending=True)
        results = []
        for b in range(B):
            idx = sorted_indices[b][:keep_count].sort()[0]
            results.append(image_features[b, idx])
        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=image_features.device, dtype=image_features.dtype)
        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
        return compressed, keep_count

    @staticmethod
    def random_compress(image_features, keep_ratio=0.35):
        """Random: Baseline random token selection."""
        B, M, d = image_features.shape
        keep_count = max(1, int(M * keep_ratio))
        results = []
        for b in range(B):
            perm = torch.randperm(M, device=image_features.device)[:keep_count].sort()[0]
            results.append(image_features[b, perm])
        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=image_features.device, dtype=image_features.dtype)
        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
        return compressed, keep_count

    @staticmethod
    def uniform_compress(image_features, keep_ratio=0.35):
        """Uniform: Uniform spatial sampling (grid-based)."""
        B, M, d = image_features.shape
        keep_count = max(1, int(M * keep_ratio))
        grid_size = int(np.sqrt(M))
        sample_grid = int(np.sqrt(keep_count))
        step = max(1, grid_size // sample_grid)
        indices = []
        for i in range(0, grid_size, step):
            for j in range(0, grid_size, step):
                idx = i * grid_size + j
                if idx < M:
                    indices.append(idx)
        indices = indices[:keep_count]
        results = []
        for b in range(B):
            idx_tensor = torch.tensor(indices, device=image_features.device)
            results.append(image_features[b, idx_tensor])
        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=image_features.device, dtype=image_features.dtype)
        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
        return compressed, len(indices)

    @staticmethod
    def tome_style_compress(image_features, importance, keep_ratio=0.35, merge_ratio=0.3):
        """ToMe-style: Token merging based on similarity."""
        B, M, d = image_features.shape
        target = max(1, int(M * keep_ratio))
        merge_count = int(target * merge_ratio)
        keep_count = target - merge_count
        sorted_indices = importance.argsort(dim=-1, descending=True)
        results = []
        for b in range(B):
            idx = sorted_indices[b]
            keep_idx = idx[:keep_count]
            merge_idx = idx[keep_count:keep_count + merge_count]
            keep_tokens = image_features[b, keep_idx]
            merge_tokens = image_features[b, merge_idx]
            if len(merge_tokens) > 0 and len(keep_tokens) > 0:
                keep_norm = F.normalize(keep_tokens, dim=-1)
                merge_norm = F.normalize(merge_tokens, dim=-1)
                similarity = torch.mm(merge_norm, keep_norm.t())
                assignments = similarity.argmax(dim=-1)
                merged = keep_tokens.clone()
                counts = torch.ones(keep_count, device=keep_tokens.device)
                for j in range(len(merge_tokens)):
                    t = assignments[j]
                    merged[t] = merged[t] + merge_tokens[j]
                    counts[t] += 1
                merged = merged / counts.unsqueeze(-1)
                results.append(merged)
            else:
                results.append(keep_tokens)
        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=image_features.device, dtype=image_features.dtype)
        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
        return compressed, keep_count

    @staticmethod
    def cls_attention_compress(image_features, attentions, v_start, v_end, keep_ratio=0.35):
        """CLS-attention: Use attention to CLS token for importance."""
        B, M, d = image_features.shape
        keep_count = max(1, int(M * keep_ratio))
        attn = attentions[-1]
        cls_attn = attn[:, :, 0, v_start:v_end].mean(dim=1)
        sorted_indices = cls_attn.argsort(dim=-1, descending=True)
        results = []
        for b in range(B):
            idx = sorted_indices[b][:keep_count].sort()[0]
            results.append(image_features[b, idx])
        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=image_features.device, dtype=image_features.dtype)
        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
        return compressed, keep_count


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

ALL_BENCHMARKS = ["pope", "textvqa", "gqa", "vqav2", "mmbench", "scienceqa", "mme", "seed_bench"]


def load_all_datasets(data_dir: str, max_samples: Optional[int] = None,
                      benchmarks: Optional[List[str]] = None) -> Dict[str, list]:
    """Load datasets for all requested benchmarks."""
    from datasets import load_dataset

    if benchmarks is None:
        benchmarks = ALL_BENCHMARKS

    datasets: Dict[str, list] = {}

    # POPE
    if "pope" in benchmarks:
        logger.info("Loading POPE...")
        try:
            ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
            samples = [
                {"question": item["question"], "answer": item["answer"], "image": item["image"]}
                for item in ds["test"]
            ]
            if max_samples:
                samples = samples[:max_samples]
            datasets["pope"] = samples
            logger.info(f"  Loaded {len(samples)} POPE samples")
        except Exception as e:
            logger.warning(f"  Failed to load POPE: {e}")

    # TextVQA
    if "textvqa" in benchmarks:
        logger.info("Loading TextVQA...")
        try:
            ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
            samples = [
                {"question": item["question"], "answer": item["answers"], "image": item["image"]}
                for item in ds["validation"]
            ]
            if max_samples:
                samples = samples[:max_samples]
            datasets["textvqa"] = samples
            logger.info(f"  Loaded {len(samples)} TextVQA samples")
        except Exception as e:
            logger.warning(f"  Failed to load TextVQA: {e}")

    # GQA
    if "gqa" in benchmarks:
        logger.info("Loading GQA...")
        try:
            ds = load_dataset("lmms-lab/GQA", "testdev_balanced_images",
                              cache_dir=os.path.join(data_dir, "gqa"))
            split_name = "testdev" if "testdev" in ds else list(ds.keys())[0]
            samples = [
                {"question": item["question"], "answer": item["answer"], "image": item["image"]}
                for item in ds[split_name]
            ]
            if max_samples:
                samples = samples[:max_samples]
            datasets["gqa"] = samples
            logger.info(f"  Loaded {len(samples)} GQA samples")
        except Exception as e:
            logger.warning(f"  Failed to load GQA: {e}")

    # VQAv2
    if "vqav2" in benchmarks:
        logger.info("Loading VQAv2...")
        try:
            ds = load_dataset("lmms-lab/VQAv2", cache_dir=os.path.join(data_dir, "vqav2"))
            split_name = "validation" if "validation" in ds else ("test" if "test" in ds else list(ds.keys())[0])
            samples = []
            for item in ds[split_name]:
                img = item.get("image", None)
                if img is None:
                    continue
                question = item.get("question", "")
                # VQAv2 has multiple answers
                answers = item.get("answers", item.get("answer", ""))
                if isinstance(answers, list) and len(answers) > 0:
                    if isinstance(answers[0], dict):
                        answers = [a.get("answer", "") for a in answers]
                samples.append({
                    "question": question,
                    "answer": answers,
                    "image": img,
                })
            if max_samples:
                samples = samples[:max_samples]
            datasets["vqav2"] = samples
            logger.info(f"  Loaded {len(samples)} VQAv2 samples")
        except Exception as e:
            logger.warning(f"  Failed to load VQAv2: {e}")

    # MMBench
    if "mmbench" in benchmarks:
        logger.info("Loading MMBench...")
        try:
            try:
                ds = load_dataset("lmms-lab/MMBench", "en",
                                  cache_dir=os.path.join(data_dir, "mmbench"))
            except Exception:
                ds = load_dataset("lmms-lab/MMBench",
                                  cache_dir=os.path.join(data_dir, "mmbench"))
            split_name = "dev" if "dev" in ds else ("test" if "test" in ds else list(ds.keys())[0])
            raw = ds[split_name]
            samples = []
            for item in raw:
                choices = []
                for letter in ["A", "B", "C", "D"]:
                    val = item.get(letter, None)
                    if val is not None and str(val).strip():
                        choices.append(str(val).strip())
                question_text = item.get("question", "")
                if choices:
                    choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                    full_question = f"{question_text}\n{choice_str}\nAnswer with the option letter."
                else:
                    full_question = question_text
                answer = item.get("answer", "")
                samples.append({
                    "question": full_question,
                    "answer": str(answer).strip(),
                    "image": item["image"],
                    "choices": choices,
                })
            if max_samples:
                samples = samples[:max_samples]
            datasets["mmbench"] = samples
            logger.info(f"  Loaded {len(samples)} MMBench samples")
        except Exception as e:
            logger.warning(f"  Failed to load MMBench: {e}")

    # ScienceQA
    if "scienceqa" in benchmarks:
        logger.info("Loading ScienceQA...")
        try:
            ds = load_dataset("derek-thomas/ScienceQA",
                              cache_dir=os.path.join(data_dir, "scienceqa"))
            split_name = "test" if "test" in ds else ("validation" if "validation" in ds else list(ds.keys())[0])
            raw = ds[split_name]
            samples = []
            for item in raw:
                img = item.get("image", None)
                if img is None:
                    continue
                choices = item.get("choices", [])
                question_text = item.get("question", "")
                if choices:
                    choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                    full_question = f"{question_text}\n{choice_str}\nAnswer with the option letter."
                else:
                    full_question = question_text
                answer_idx = item.get("answer", 0)
                answer_letter = chr(65 + int(answer_idx)) if isinstance(answer_idx, (int, float)) else str(answer_idx).strip()
                samples.append({
                    "question": full_question,
                    "answer": answer_letter,
                    "image": img,
                    "choices": choices,
                })
            if max_samples:
                samples = samples[:max_samples]
            datasets["scienceqa"] = samples
            logger.info(f"  Loaded {len(samples)} ScienceQA (with image) samples")
        except Exception as e:
            logger.warning(f"  Failed to load ScienceQA: {e}")

    # MME
    if "mme" in benchmarks:
        logger.info("Loading MME...")
        try:
            try:
                ds = load_dataset("lmms-lab/MME",
                                  cache_dir=os.path.join(data_dir, "mme"))
            except Exception:
                ds = load_dataset("parquet",
                                  data_files=os.path.join(data_dir, "mme", "*.parquet"),
                                  cache_dir=os.path.join(data_dir, "mme"))
            split_name = "test" if "test" in ds else list(ds.keys())[0]
            raw = ds[split_name]
            samples = []
            for item in raw:
                img = item.get("image", None)
                if img is None:
                    continue
                question = item.get("question", "")
                answer = item.get("answer", "")
                category = item.get("category", item.get("question_type", "unknown"))
                samples.append({
                    "question": question,
                    "answer": str(answer).strip(),
                    "image": img,
                    "category": str(category),
                })
            if max_samples:
                samples = samples[:max_samples]
            datasets["mme"] = samples
            logger.info(f"  Loaded {len(samples)} MME samples")
        except Exception as e:
            logger.warning(f"  Failed to load MME: {e}")

    # SEED-Bench
    if "seed_bench" in benchmarks:
        logger.info("Loading SEED-Bench...")
        try:
            ds = load_dataset("lmms-lab/SEED-Bench",
                              cache_dir=os.path.join(data_dir, "seed_bench"))
            split_name = "test" if "test" in ds else list(ds.keys())[0]
            raw = ds[split_name]
            samples = []
            for item in raw:
                img = item.get("image", None)
                if img is None:
                    continue
                question_text = item.get("question", "")
                choices = []
                for key in ["choice_a", "choice_b", "choice_c", "choice_d"]:
                    val = item.get(key, None)
                    if val is not None and str(val).strip():
                        choices.append(str(val).strip())
                if not choices:
                    for letter in ["A", "B", "C", "D"]:
                        val = item.get(letter, None)
                        if val is not None and str(val).strip():
                            choices.append(str(val).strip())

                if choices:
                    choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                    full_question = f"{question_text}\n{choice_str}\nAnswer with the option letter."
                else:
                    full_question = question_text

                answer = item.get("answer", "")
                samples.append({
                    "question": full_question,
                    "answer": str(answer).strip(),
                    "image": img,
                    "choices": choices,
                })
            if max_samples:
                samples = samples[:max_samples]
            datasets["seed_bench"] = samples
            logger.info(f"  Loaded {len(samples)} SEED-Bench samples")
        except Exception as e:
            logger.warning(f"  Failed to load SEED-Bench: {e}")

    return datasets


# ---------------------------------------------------------------------------
# Benchmark-Specific Evaluation Logic
# ---------------------------------------------------------------------------

def _eval_pope(pred_text: str, gt_text: str) -> bool:
    pred = "yes" if "yes" in pred_text.lower() else "no"
    gt = gt_text.lower().strip()
    return pred == gt


def _eval_textvqa(pred_text: str, gt_answers) -> bool:
    pred = pred_text.lower().strip()
    if isinstance(gt_answers, list):
        gt_list = [a.lower().strip() for a in gt_answers]
    else:
        gt_list = [str(gt_answers).lower().strip()]
    for gt in gt_list:
        if pred == gt:
            return True
        if gt in pred or pred in gt:
            return True
    return False


def _eval_gqa(pred_text: str, gt_text: str) -> bool:
    pred_word = pred_text.lower().strip().split()[0] if pred_text.strip() else ""
    gt = gt_text.lower().strip()
    return pred_word == gt or gt in pred_word


def _eval_vqav2(pred_text: str, gt_answers) -> bool:
    """VQAv2: soft accuracy (min(#humans that said ans / 3, 1))."""
    pred = pred_text.lower().strip()
    if isinstance(gt_answers, list):
        gt_list = [str(a).lower().strip() for a in gt_answers]
    else:
        gt_list = [str(gt_answers).lower().strip()]

    # Count exact matches
    match_count = sum(1 for gt in gt_list if pred == gt)
    # Standard VQAv2: min(matches/3, 1)
    if match_count > 0:
        return True  # simplified binary
    # Relaxed: substring match
    for gt in gt_list:
        if gt in pred or pred in gt:
            return True
    return False


def _extract_choice_letter(text: str) -> str:
    text = text.strip()
    if text and text[0].upper() in "ABCD":
        return text[0].upper()
    import re
    m = re.search(r'\b([A-D])\b', text.upper())
    if m:
        return m.group(1)
    for ch in text.upper():
        if ch in "ABCD":
            return ch
    return ""


def _eval_mmbench(pred_text: str, gt_text: str) -> bool:
    pred_letter = _extract_choice_letter(pred_text)
    gt_letter = gt_text.strip().upper()
    if len(gt_letter) == 1 and gt_letter in "ABCD":
        return pred_letter == gt_letter
    gt_extracted = _extract_choice_letter(gt_text)
    return pred_letter == gt_extracted


def _eval_scienceqa(pred_text: str, gt_text: str) -> bool:
    return _eval_mmbench(pred_text, gt_text)


def _eval_mme(pred_text: str, gt_text: str) -> bool:
    pred = "yes" if "yes" in pred_text.lower() else "no"
    gt = gt_text.lower().strip()
    if gt in ("yes", "no"):
        return pred == gt
    if gt in ("1", "0"):
        gt_yn = "yes" if gt == "1" else "no"
        return pred == gt_yn
    return pred == gt


def _eval_seed_bench(pred_text: str, gt_text: str) -> bool:
    return _eval_mmbench(pred_text, gt_text)


def evaluate_sample(benchmark: str, pred_text: str, gt, **kwargs) -> bool:
    if benchmark == "pope":
        return _eval_pope(pred_text, gt)
    elif benchmark == "textvqa":
        return _eval_textvqa(pred_text, gt)
    elif benchmark == "gqa":
        return _eval_gqa(pred_text, gt)
    elif benchmark == "vqav2":
        return _eval_vqav2(pred_text, gt)
    elif benchmark == "mmbench":
        return _eval_mmbench(pred_text, gt)
    elif benchmark == "scienceqa":
        return _eval_scienceqa(pred_text, gt)
    elif benchmark == "mme":
        return _eval_mme(pred_text, gt)
    elif benchmark == "seed_bench":
        return _eval_seed_bench(pred_text, gt)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def _max_new_tokens_for_benchmark(benchmark: str) -> int:
    if benchmark in ("pope", "mme"):
        return 10
    elif benchmark in ("mmbench", "scienceqa", "seed_bench"):
        return 15
    elif benchmark == "textvqa":
        return 20
    elif benchmark in ("gqa", "vqav2"):
        return 10
    return 15


def compute_mme_total_score(correct_list: List[bool], samples: List[dict]) -> float:
    return float(sum(correct_list))


# ---------------------------------------------------------------------------
# FLOPs Computation
# ---------------------------------------------------------------------------

def compute_flops_estimate(method_name: str, num_visual: int = 576,
                           num_layers: int = 32, keep_ratio: float = 0.35,
                           complexity: float = 0.5) -> Dict[str, float]:
    """Estimate prefill FLOPs as layer-tokens for different methods.

    Returns dict with total_layer_tokens, flops_reduction vs baseline.
    """
    if method_name == "baseline":
        total = num_layers * num_visual
        return {"layer_tokens": total, "reduction": 0.0}

    elif method_name == "taps_vlm":
        # Progressive: use schedule
        schedule = complexity_to_schedule(complexity, num_visual, pruning_layers=[18, 26])
        sorted_layers = sorted(schedule.keys())

        total = 0
        prev_count = num_visual
        prev_layer = 0
        for pruning_layer in sorted_layers:
            # Layers before this pruning layer process prev_count tokens
            num_layers_segment = pruning_layer + 1 - prev_layer
            total += num_layers_segment * prev_count
            prev_count = schedule[pruning_layer]
            prev_layer = pruning_layer + 1

        # Remaining layers after last pruning layer
        remaining_layers = num_layers - prev_layer
        total += remaining_layers * prev_count

        baseline = num_layers * num_visual
        return {"layer_tokens": total, "reduction": 1.0 - total / baseline}

    elif method_name in ("fastv", "tome"):
        # Faithful single-pass: prune at layer 2
        kept = max(1, int(num_visual * keep_ratio))
        pruning_layer = 2
        total = (pruning_layer + 1) * num_visual + (num_layers - pruning_layer - 1) * kept
        baseline = num_layers * num_visual
        return {"layer_tokens": total, "reduction": 1.0 - total / baseline}

    else:
        # Two-pass methods: full forward + generation on compressed
        kept = max(1, int(num_visual * keep_ratio))
        # Pass 1: full forward (all layers * all tokens)
        # Pass 2: generation forward (all layers * kept tokens)
        total = num_layers * num_visual + num_layers * kept
        baseline = num_layers * num_visual
        return {"layer_tokens": total, "reduction": 1.0 - total / baseline}


# ---------------------------------------------------------------------------
# Core Evaluation Helpers
# ---------------------------------------------------------------------------

def _evaluate_with_faithful_progressive(model, sample, method_name, config):
    """Evaluate with faithful single-pass progressive pruning.

    This implements methods like FastV as they're described in the original paper:
    single forward pass with pruning at a specific layer. This is a fair comparison
    because the importance is computed from immature early-layer attention, not from
    a full forward pass.

    FastV (ECCV 2024): prune at layer 2 using layer-2 attention
    """
    inputs = model._prepare_inputs(sample["image"], sample["question"])
    v_start, v_end, actual_num_visual = model._find_visual_range(inputs["input_ids"])

    inputs_embeds = model._get_inputs_embeds(inputs)

    keep_ratio = config.get("keep_ratio", 0.35)
    pruning_layer = config.get("pruning_layer", 2)
    keep_count = max(1, int(actual_num_visual * keep_ratio))

    # Build schedule for single-layer pruning
    schedule = {pruning_layer: keep_count}

    attention_mask = torch.ones(
        inputs_embeds.shape[0], inputs_embeds.shape[1],
        device=model.device, dtype=torch.long,
    )

    # Use our progressive pruner infrastructure with the method's pruning layer
    # Temporarily override pruner settings for faithful reproduction
    old_layers = model.pruner.pruning_layers
    old_sample_layers = model.pruner.importance_sample_layers
    model.pruner.pruning_layers = [pruning_layer]
    model.pruner.importance_sample_layers = list(range(0, pruning_layer + 1))
    model.pruner.enable_selective_merge = False

    try:
        past_kv, hidden_states, position_ids, stats = model.pruner.prefill(
            model.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
            vit_importance=None,  # No ViT prior for baseline methods
        )

        max_tokens = _max_new_tokens_for_benchmark(config.get("_benchmark", "pope"))
        eos_id = model.processor.tokenizer.eos_token_id or 2
        gen_ids = model.pruner.generate(
            model.model, past_kv, hidden_states, position_ids,
            max_new_tokens=max_tokens, eos_token_id=eos_id,
        )
        answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    finally:
        model.pruner.pruning_layers = old_layers
        model.pruner.importance_sample_layers = old_sample_layers

    return {"answer": answer, "kept_tokens": keep_count}


def _evaluate_with_sota_method(model, sample, method_name, config):
    """Evaluate with SOTA method.

    For methods with faithful single-pass implementations (fastv, tome),
    uses progressive pruning at the method's canonical layer.
    For others, falls back to two-pass approach.
    """
    # Faithful single-pass implementations for key baselines
    if method_name == "fastv":
        return _evaluate_with_faithful_progressive(
            model, sample, method_name,
            {**config, "pruning_layer": 2},  # FastV: layer 2
        )
    if method_name == "tome":
        return _evaluate_with_faithful_progressive(
            model, sample, method_name,
            {**config, "pruning_layer": 2},  # ToMe-style: also early layer
        )

    # Two-pass fallback for other methods (random, uniform, cls_attention)
    inputs = model._prepare_inputs(sample["image"], sample["question"])

    with torch.no_grad():
        outputs = model.model(**inputs, output_attentions=True, output_hidden_states=True, return_dict=True)

    attentions = outputs.attentions
    hidden_states = outputs.hidden_states

    image_token_id = model.model.config.image_token_index
    img_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
    v_start = img_pos[0].item() if len(img_pos) > 0 else 5
    actual_num_visual = len(img_pos) if len(img_pos) > 0 else 576
    v_end = v_start + actual_num_visual

    full_embeds = hidden_states[0]
    visual_embeds = full_embeds[:, v_start:v_end, :]

    keep_ratio = config.get("keep_ratio", 0.35)

    importance = model.compressor.compute_importance_from_attention(
        attentions, v_start, v_end, use_deep_guide=False, num_layers=1
    )

    if method_name == "random":
        compressed, kept = SOTAMethods.random_compress(visual_embeds, keep_ratio)
    elif method_name == "uniform":
        compressed, kept = SOTAMethods.uniform_compress(visual_embeds, keep_ratio)
    elif method_name == "cls_attention":
        compressed, kept = SOTAMethods.cls_attention_compress(
            visual_embeds, attentions, v_start, v_end, keep_ratio)
    else:
        return {"answer": "", "kept_tokens": 0}

    pre = full_embeds[:, :v_start, :]
    post = full_embeds[:, v_end:, :]
    compressed_embeds = torch.cat([pre, compressed, post], dim=1)

    max_tokens = _max_new_tokens_for_benchmark(config.get("_benchmark", "pope"))
    new_attention_mask = torch.ones(1, compressed_embeds.shape[1], device=model.device, dtype=torch.long)

    gen_outputs = model.model.generate(
        inputs_embeds=compressed_embeds,
        attention_mask=new_attention_mask,
        max_new_tokens=max_tokens,
        do_sample=False,
    )

    answer = model.processor.tokenizer.decode(gen_outputs[0], skip_special_tokens=True).strip()
    return {"answer": answer, "kept_tokens": kept}


# ---------------------------------------------------------------------------
# Latency and Memory Measurement
# ---------------------------------------------------------------------------

def measure_method_latency(model, sample, method_name, config, num_warmup=2, num_runs=5):
    benchmark = config.get("_benchmark", "pope")
    max_tokens = _max_new_tokens_for_benchmark(benchmark)

    def _run_once():
        if method_name == "baseline":
            model.generate_baseline(sample["image"], sample["question"], max_new_tokens=max_tokens)
        elif method_name == "taps_vlm":
            model.generate_with_compression(
                sample["image"], sample["question"],
                max_new_tokens=max_tokens, method="taps_vlm",
                use_progressive=True,
            )
        else:
            _evaluate_with_sota_method(model, sample, method_name, config)

    for _ in range(num_warmup):
        try:
            _run_once()
        except Exception:
            pass

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(num_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            _run_once()
        except Exception:
            continue
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    if not times:
        return 0.0
    return float(np.mean(times))


def measure_method_memory(model, sample, method_name, config):
    if not torch.cuda.is_available():
        return 0.0

    benchmark = config.get("_benchmark", "pope")
    max_tokens = _max_new_tokens_for_benchmark(benchmark)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    try:
        if method_name == "baseline":
            model.generate_baseline(sample["image"], sample["question"], max_new_tokens=max_tokens)
        elif method_name == "taps_vlm":
            model.generate_with_compression(
                sample["image"], sample["question"],
                max_new_tokens=max_tokens, method="taps_vlm",
                use_progressive=True,
            )
        else:
            _evaluate_with_sota_method(model, sample, method_name, config)
    except Exception:
        pass

    peak = torch.cuda.max_memory_allocated()
    return (peak - mem_before) / (1024 ** 2)


# ---------------------------------------------------------------------------
# Main Multi-Benchmark Evaluation
# ---------------------------------------------------------------------------

def evaluate_sota_methods_all_benchmarks(
    model,
    all_datasets: Dict[str, list],
    methods_config: Dict[str, dict],
    output_dir: str,
    latency_sample_idx: int = 0,
    latency_warmup: int = 2,
    latency_runs: int = 5,
):
    method_results: Dict[str, Dict] = {}
    for method_name in methods_config:
        method_results[method_name] = {}

    benchmark_order = [b for b in ALL_BENCHMARKS if b in all_datasets]

    # Evaluate each benchmark x method
    for benchmark in benchmark_order:
        samples = all_datasets[benchmark]
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmark: {benchmark.upper()} ({len(samples)} samples)")
        logger.info(f"{'='*60}")

        for method_name, config in methods_config.items():
            logger.info(f"  Method: {method_name}")

            config_with_bm = dict(config)
            config_with_bm["_benchmark"] = benchmark

            max_tokens = _max_new_tokens_for_benchmark(benchmark)

            correct_count = 0
            total_count = 0
            kept_tokens_list: List[int] = []
            correct_flags: List[bool] = []
            flops_reductions: List[float] = []

            for sample in tqdm(samples, desc=f"{benchmark}/{method_name}"):
                try:
                    if method_name == "baseline":
                        answer = model.generate_baseline(
                            sample["image"], sample["question"], max_new_tokens=max_tokens
                        )
                        kept_tokens_list.append(576)
                    elif method_name == "taps_vlm":
                        result = model.generate_with_compression(
                            sample["image"], sample["question"],
                            max_new_tokens=max_tokens, method="taps_vlm",
                            use_progressive=True,
                        )
                        answer = result["answer"]
                        kept_tokens_list.append(result.get("kept_tokens", 0))
                        flops_stats = result.get("flops_stats", {})
                        if flops_stats:
                            flops_reductions.append(flops_stats.get("flops_reduction", 0))
                    else:
                        result = _evaluate_with_sota_method(model, sample, method_name, config_with_bm)
                        answer = result["answer"]
                        kept_tokens_list.append(result.get("kept_tokens", 0))

                    is_correct = evaluate_sample(benchmark, answer, sample["answer"])
                    if is_correct:
                        correct_count += 1
                    correct_flags.append(is_correct)
                    total_count += 1

                except Exception as e:
                    logger.warning(f"    Error on sample: {e}")
                    correct_flags.append(False)
                    total_count += 1
                    continue

            if benchmark == "mme":
                score = compute_mme_total_score(correct_flags, samples)
            else:
                score = correct_count / max(total_count, 1) * 100.0

            avg_tokens = float(np.mean(kept_tokens_list)) if kept_tokens_list else 0.0

            method_results[method_name][benchmark] = score
            method_results[method_name][f"{benchmark}_correct"] = correct_count
            method_results[method_name][f"{benchmark}_total"] = total_count
            method_results[method_name][f"{benchmark}_avg_tokens"] = avg_tokens

            if flops_reductions:
                method_results[method_name][f"{benchmark}_avg_flops_reduction"] = float(np.mean(flops_reductions))

            if benchmark == "mme":
                logger.info(f"    Score (total): {score:.0f}, Tokens: {avg_tokens:.0f}")
            else:
                logger.info(f"    Accuracy: {score:.1f}%, Tokens: {avg_tokens:.0f}")
            if flops_reductions:
                logger.info(f"    Avg FLOPs reduction: {np.mean(flops_reductions):.1%}")

    # Latency and Memory measurement
    logger.info(f"\n{'='*60}")
    logger.info("Measuring latency and memory per method")
    logger.info(f"{'='*60}")

    first_benchmark = benchmark_order[0] if benchmark_order else None
    if first_benchmark:
        lat_sample = all_datasets[first_benchmark][latency_sample_idx]
        for method_name, config in methods_config.items():
            config_with_bm = dict(config)
            config_with_bm["_benchmark"] = first_benchmark

            latency = measure_method_latency(
                model, lat_sample, method_name, config_with_bm,
                num_warmup=latency_warmup, num_runs=latency_runs,
            )
            memory = measure_method_memory(model, lat_sample, method_name, config_with_bm)

            method_results[method_name]["latency_ms"] = latency
            method_results[method_name]["memory_mb"] = memory
            logger.info(f"  {method_name}: latency={latency:.1f}ms, memory={memory:.0f}MB")

    # FLOPs estimates
    for method_name, config in methods_config.items():
        keep_ratio = config.get("keep_ratio", 0.35)
        flops = compute_flops_estimate(method_name, keep_ratio=keep_ratio)
        method_results[method_name]["est_layer_tokens"] = flops["layer_tokens"]
        method_results[method_name]["est_flops_reduction"] = flops["reduction"]

    # Compute per-method token counts and average score
    for method_name in methods_config:
        all_tok = [method_results[method_name].get(f"{b}_avg_tokens", 0) for b in benchmark_order]
        method_results[method_name]["tokens"] = float(np.mean(all_tok)) if all_tok else 0.0

        scores_for_avg = []
        for b in benchmark_order:
            s = method_results[method_name].get(b, None)
            if s is not None:
                if b == "mme":
                    total = method_results[method_name].get(f"{b}_total", 1)
                    scores_for_avg.append(s / max(total, 1) * 100.0)
                else:
                    scores_for_avg.append(s)
        method_results[method_name]["avg"] = float(np.mean(scores_for_avg)) if scores_for_avg else 0.0

    # Save results
    with open(os.path.join(output_dir, "sota_comparison.json"), "w") as f:
        json.dump(method_results, f, indent=2)

    _format_comprehensive_sota_table(method_results, benchmark_order, output_dir)

    return method_results


# ---------------------------------------------------------------------------
# Ablation Experiments
# ---------------------------------------------------------------------------

def run_ablation_experiments(
    model_path: str,
    data_dir: str,
    output_dir: str,
    max_samples: int = 500,
    benchmarks: Optional[List[str]] = None,
):
    """Run ablation experiments for the paper.

    Ablations:
    1. Component ablation: progressive-only, TCP-only, full TAPS-VLM, + merge
    2. Pruning layer selection: {2} vs {2,8} vs {2,8,16} vs {2,6,12,18}
    3. TCP ablation: keyword vs learned vs oracle
    4. Compression rate curves: 20% to 70%
    """
    if benchmarks is None:
        benchmarks = ["pope", "textvqa"]

    os.makedirs(output_dir, exist_ok=True)

    # Load datasets
    all_datasets = load_all_datasets(data_dir, max_samples, benchmarks)
    if not all_datasets:
        logger.error("No datasets loaded for ablation.")
        return

    ablation_results = {}

    # ------------------------------------------------------------------
    # Ablation 1: Component ablation
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("Ablation 1: Component ablation")
    logger.info("=" * 60)

    configs = {
        "baseline": {"pruning_layers": None, "method": "none"},
        "progressive_only": {"pruning_layers": None, "tcp_checkpoint": None,
                              "enable_selective_merge": False},
        "taps_vlm_full": {"pruning_layers": None, "tcp_checkpoint": None,
                          "enable_selective_merge": False},
        "taps_vlm_merge": {"pruning_layers": None, "tcp_checkpoint": None,
                           "enable_selective_merge": True},
    }

    for config_name, cfg in configs.items():
        logger.info(f"\n  Config: {config_name}")

        model = LLaVATAPSModel(
            model_path,
            pruning_layers=cfg.get("pruning_layers"),
            tcp_checkpoint=cfg.get("tcp_checkpoint"),
            enable_selective_merge=cfg.get("enable_selective_merge", False),
        )

        results = {}
        for benchmark in benchmarks:
            if benchmark not in all_datasets:
                continue
            samples = all_datasets[benchmark]
            max_tokens = _max_new_tokens_for_benchmark(benchmark)

            correct = 0
            total = 0
            kept_tokens = []

            for sample in tqdm(samples, desc=f"{config_name}/{benchmark}"):
                try:
                    if cfg.get("method") == "none":
                        answer = model.generate_baseline(
                            sample["image"], sample["question"], max_new_tokens=max_tokens)
                        kept_tokens.append(576)
                    else:
                        result = model.generate_with_compression(
                            sample["image"], sample["question"],
                            max_new_tokens=max_tokens, use_progressive=True,
                        )
                        answer = result["answer"]
                        kept_tokens.append(result.get("kept_tokens", 0))

                    if evaluate_sample(benchmark, answer, sample["answer"]):
                        correct += 1
                    total += 1
                except Exception as e:
                    logger.warning(f"    Error: {e}")
                    total += 1

            score = correct / max(total, 1) * 100.0
            results[benchmark] = {
                "accuracy": score,
                "avg_tokens": float(np.mean(kept_tokens)) if kept_tokens else 0,
            }
            logger.info(f"    {benchmark}: {score:.1f}%, tokens={np.mean(kept_tokens):.0f}")

        ablation_results[config_name] = results
        del model
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Ablation 2: Pruning layer selection
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("Ablation 2: Pruning layer selection")
    logger.info("=" * 60)

    layer_configs = {
        "layers_2": [2],
        "layers_2_8": [2, 8],
        "layers_2_8_16": [2, 8, 16],
        "layers_2_6_12_18": [2, 6, 12, 18],
    }

    for config_name, pruning_layers in layer_configs.items():
        logger.info(f"\n  Config: {config_name} (layers={pruning_layers})")

        model = LLaVATAPSModel(model_path, pruning_layers=pruning_layers)

        results = {}
        for benchmark in benchmarks:
            if benchmark not in all_datasets:
                continue
            samples = all_datasets[benchmark]
            max_tokens = _max_new_tokens_for_benchmark(benchmark)

            correct = 0
            total = 0
            kept_tokens = []

            for sample in tqdm(samples, desc=f"{config_name}/{benchmark}"):
                try:
                    result = model.generate_with_compression(
                        sample["image"], sample["question"],
                        max_new_tokens=max_tokens, use_progressive=True,
                    )
                    answer = result["answer"]
                    kept_tokens.append(result.get("kept_tokens", 0))

                    if evaluate_sample(benchmark, answer, sample["answer"]):
                        correct += 1
                    total += 1
                except Exception as e:
                    logger.warning(f"    Error: {e}")
                    total += 1

            score = correct / max(total, 1) * 100.0
            results[benchmark] = {
                "accuracy": score,
                "avg_tokens": float(np.mean(kept_tokens)) if kept_tokens else 0,
            }
            logger.info(f"    {benchmark}: {score:.1f}%, tokens={np.mean(kept_tokens):.0f}")

        ablation_results[f"layer_ablation_{config_name}"] = results
        del model
        torch.cuda.empty_cache()

    # Save all ablation results
    with open(os.path.join(output_dir, "ablation_results.json"), "w") as f:
        json.dump(ablation_results, f, indent=2)

    logger.info(f"\nAblation results saved to {output_dir}/ablation_results.json")
    return ablation_results


# ---------------------------------------------------------------------------
# Compression Rate Sweep
# ---------------------------------------------------------------------------

def run_compression_sweep(
    model_path: str,
    data_dir: str,
    output_dir: str,
    max_samples: int = 500,
    benchmarks: Optional[List[str]] = None,
):
    """Run compression rate sweep from 20% to 70%."""
    if benchmarks is None:
        benchmarks = ["pope", "textvqa"]

    os.makedirs(output_dir, exist_ok=True)

    all_datasets = load_all_datasets(data_dir, max_samples, benchmarks)
    if not all_datasets:
        logger.error("No datasets loaded for compression sweep.")
        return

    # Test compression rates by varying complexity override
    # complexity 0.0 = max compression, complexity 1.0 = min compression
    sweep_points = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]

    sweep_results = {}

    model = LLaVATAPSModel(model_path)

    for complexity_override in sweep_points:
        schedule = complexity_to_schedule(complexity_override, 576, pruning_layers=model.pruner.pruning_layers)
        final_tokens = schedule[max(schedule.keys())]
        compression_pct = (1 - final_tokens / 576) * 100

        logger.info(f"\n  Complexity={complexity_override:.2f}, "
                     f"schedule={schedule}, "
                     f"final_tokens={final_tokens}, "
                     f"compression={compression_pct:.0f}%")

        results = {}
        for benchmark in benchmarks:
            if benchmark not in all_datasets:
                continue
            samples = all_datasets[benchmark]
            max_tokens = _max_new_tokens_for_benchmark(benchmark)

            correct = 0
            total = 0

            for sample in tqdm(samples, desc=f"c={complexity_override:.2f}/{benchmark}"):
                try:
                    # Override complexity prediction
                    inputs = model._prepare_inputs(sample["image"], sample["question"])
                    v_start, v_end, actual_num_visual = model._find_visual_range(inputs["input_ids"])

                    inputs_embeds = model._get_inputs_embeds(inputs)
                    forced_schedule = complexity_to_schedule(complexity_override, actual_num_visual, pruning_layers=model.pruner.pruning_layers)

                    attention_mask = torch.ones(
                        inputs_embeds.shape[0], inputs_embeds.shape[1],
                        device=model.device, dtype=torch.long,
                    )

                    past_kv, hidden, pos_ids, stats = model.pruner.prefill(
                        model.model, inputs_embeds, v_start, v_end,
                        forced_schedule, attention_mask,
                    )

                    eos_id = model.processor.tokenizer.eos_token_id or 2
                    gen_ids = model.pruner.generate(
                        model.model, past_kv, hidden, pos_ids,
                        max_new_tokens=max_tokens, eos_token_id=eos_id,
                    )

                    answer = model.processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()

                    if evaluate_sample(benchmark, answer, sample["answer"]):
                        correct += 1
                    total += 1

                except Exception as e:
                    logger.warning(f"    Error: {e}")
                    total += 1

            score = correct / max(total, 1) * 100.0
            results[benchmark] = score
            logger.info(f"    {benchmark}: {score:.1f}%")

        sweep_results[f"c={complexity_override:.2f}"] = {
            "complexity": complexity_override,
            "final_tokens": final_tokens,
            "compression_pct": compression_pct,
            "scores": results,
        }

    del model
    torch.cuda.empty_cache()

    with open(os.path.join(output_dir, "compression_sweep.json"), "w") as f:
        json.dump(sweep_results, f, indent=2)

    logger.info(f"\nCompression sweep saved to {output_dir}/compression_sweep.json")
    return sweep_results


# ---------------------------------------------------------------------------
# Table Formatting
# ---------------------------------------------------------------------------

METHOD_DISPLAY = {
    "baseline":       ("Baseline",        "576"),
    "taps_vlm":       ("TAPS-VLM (Ours)", "adaptive"),
    "fastv":          ("FastV",           "~201"),
    "random":         ("Random Pruning",  "~201"),
    "uniform":        ("Uniform Sample",  "~201"),
    "tome":           ("ToMe-style",      "~201"),
    "cls_attention":  ("CLS-Attention",   "~201"),
}


def _format_comprehensive_sota_table(
    results: Dict[str, Dict],
    benchmark_order: List[str],
    output_dir: str,
):
    header_map = {
        "pope": "POPE", "textvqa": "TextVQA", "gqa": "GQA",
        "vqav2": "VQAv2", "mmbench": "MMBench", "scienceqa": "ScienceQA",
        "mme": "MME", "seed_bench": "SEED",
    }
    bm_headers = [header_map.get(b, b.upper()) for b in benchmark_order]

    col_widths = {"method": 20, "tokens": 8, "flops": 12, "latency": 10, "memory": 10}
    bm_col_width = 9

    lines: List[str] = []
    lines.append("=" * 140)
    lines.append("TAPS-VLM vs SOTA Methods -- Comprehensive Multi-Benchmark Comparison")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 140)

    # Header row
    hdr = f"{'Method':<{col_widths['method']}} | {'Tokens':>{col_widths['tokens']}}"
    for bh in bm_headers:
        hdr += f" | {bh:>{bm_col_width}}"
    hdr += f" | {'Avg':>{bm_col_width}}"
    hdr += f" | {'FLOPs Red.':>{col_widths['flops']}}"
    hdr += f" | {'Latency':>{col_widths['latency']}} | {'Memory':>{col_widths['memory']}}"
    lines.append(hdr)

    sep = "-" * col_widths["method"] + "-+-" + "-" * col_widths["tokens"]
    for _ in bm_headers:
        sep += "-+-" + "-" * bm_col_width
    sep += "-+-" + "-" * bm_col_width  # Avg
    sep += "-+-" + "-" * col_widths["flops"]
    sep += "-+-" + "-" * col_widths["latency"]
    sep += "-+-" + "-" * col_widths["memory"]
    lines.append(sep)

    priority = ["baseline", "taps_vlm"]
    ordered_methods = [m for m in priority if m in results]
    remaining = sorted(
        [m for m in results if m not in priority],
        key=lambda m: results[m].get("avg", 0),
        reverse=True,
    )
    ordered_methods.extend(remaining)

    for method_name in ordered_methods:
        data = results[method_name]
        display_name = METHOD_DISPLAY.get(method_name, (method_name, ""))[0]
        actual_tokens = data.get("tokens", 0)
        if actual_tokens > 0:
            display_tokens = f"~{actual_tokens:.0f}" if method_name != "baseline" else f"{actual_tokens:.0f}"
        else:
            display_tokens = METHOD_DISPLAY.get(method_name, (method_name, "?"))[1]

        row = f"{display_name:<{col_widths['method']}} | {display_tokens:>{col_widths['tokens']}}"

        for bm in benchmark_order:
            val = data.get(bm, None)
            if val is None:
                row += f" | {'--':>{bm_col_width}}"
            elif bm == "mme":
                row += f" | {val:>{bm_col_width}.0f}"
            else:
                row += f" | {val:>{bm_col_width}.1f}"

        avg_val = data.get("avg", 0)
        row += f" | {avg_val:>{bm_col_width}.1f}"

        flops_red = data.get("est_flops_reduction", 0)
        row += f" | {flops_red:>{col_widths['flops'] - 1}.0%}"

        lat = data.get("latency_ms", 0)
        row += f" | {lat:>{col_widths['latency'] - 2}.0f}ms"

        mem = data.get("memory_mb", 0)
        row += f" | {mem:>{col_widths['memory'] - 2}.0f}MB"

        if method_name == "taps_vlm":
            row += "  **"

        lines.append(row)

    lines.append("=" * 140)
    lines.append("")
    lines.append("Notes:")
    lines.append("  - Accuracy (%) for POPE/TextVQA/GQA/VQAv2/MMBench/ScienceQA/SEED. MME: total score.")
    lines.append("  - FLOPs Red.: estimated prefill FLOPs reduction vs baseline (layer-tokens analysis).")
    lines.append("  - TAPS-VLM uses progressive KV-cache pruning (single pass) — genuine FLOPs savings.")
    lines.append("  - Other methods use two-pass: full forward for attention + generation on compressed tokens.")
    lines.append("  - ** marks our method (TAPS-VLM).")
    lines.append("")

    table = "\n".join(lines)
    print(table)

    with open(os.path.join(output_dir, "sota_table.txt"), "w") as f:
        f.write(table)
    logger.info(f"Table saved to {os.path.join(output_dir, 'sota_table.txt')}")


# ---------------------------------------------------------------------------
# Legacy single-benchmark evaluation (kept for backward compatibility)
# ---------------------------------------------------------------------------

def evaluate_sota_methods(model, samples, methods_config, output_dir):
    results = {}
    for method_name, config in methods_config.items():
        logger.info(f"\nEvaluating: {method_name}")
        correct = 0
        total = len(samples)
        kept_tokens_list = []
        for sample in tqdm(samples, desc=method_name):
            try:
                if method_name == "baseline":
                    answer = model.generate_baseline(sample["image"], sample["question"], max_new_tokens=10)
                    kept_tokens_list.append(576)
                elif method_name == "taps_vlm":
                    result = model.generate_with_compression(
                        sample["image"], sample["question"],
                        max_new_tokens=10, method="taps_vlm", use_progressive=True,
                    )
                    answer = result["answer"]
                    kept_tokens_list.append(result.get("kept_tokens", 0))
                else:
                    result = _evaluate_with_sota_method(model, sample, method_name, config)
                    answer = result["answer"]
                    kept_tokens_list.append(result.get("kept_tokens", 0))
                pred = "yes" if "yes" in answer.lower() else "no"
                gt = sample["answer"].lower().strip()
                if pred == gt:
                    correct += 1
            except Exception as e:
                logger.warning(f"Error: {e}")
                continue
        accuracy = correct / max(total, 1) * 100
        avg_tokens = np.mean(kept_tokens_list) if kept_tokens_list else 0
        compression = (1 - avg_tokens / 576) * 100 if avg_tokens > 0 else 0
        results[method_name] = {
            "accuracy": accuracy,
            "avg_tokens": avg_tokens,
            "compression": compression,
            "correct": correct,
            "total": total,
        }
        logger.info(f"  Accuracy: {accuracy:.1f}%, Tokens: {avg_tokens:.0f}, Compression: {compression:.0f}%")

    with open(os.path.join(output_dir, "sota_comparison.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="TAPS-VLM SOTA Comparison across multiple benchmarks"
    )
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to LLaVA model")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Root data / cache directory")
    parser.add_argument("--output_dir", type=str, default="./experiments/sota",
                        help="Directory for output files")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max samples per benchmark (0 = unlimited / full test set)")
    parser.add_argument("--benchmarks", type=str, nargs="+",
                        default=ALL_BENCHMARKS,
                        choices=ALL_BENCHMARKS,
                        help="Which benchmarks to evaluate (default: all 8)")
    parser.add_argument("--tcp_checkpoint", type=str, default=None,
                        help="Path to trained TCP checkpoint (.pt file)")
    parser.add_argument("--enable_merge", action="store_true",
                        help="Enable selective merge in progressive pruning")
    parser.add_argument("--pruning_layers", type=int, nargs="+", default=None,
                        help="Override pruning layers (e.g., --pruning_layers 2 8 16)")
    parser.add_argument("--keep_ratio", type=float, default=0.35,
                        help="Keep ratio for baseline methods (default: 0.35 = 35%)")
    parser.add_argument("--pope_only", action="store_true",
                        help="Legacy mode: only run POPE")
    parser.add_argument("--latency_warmup", type=int, default=2)
    parser.add_argument("--latency_runs", type=int, default=5)

    # Ablation and sweep modes
    parser.add_argument("--ablation", action="store_true",
                        help="Run ablation experiments")
    parser.add_argument("--compression_sweep", action="store_true",
                        help="Run compression rate sweep (20%%-70%%)")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    max_samples = args.max_samples if args.max_samples > 0 else None

    # Ablation mode
    if args.ablation:
        run_ablation_experiments(
            args.model_path, args.data_dir, args.output_dir,
            max_samples=max_samples or 500,
            benchmarks=args.benchmarks,
        )
        return

    # Compression sweep mode
    if args.compression_sweep:
        run_compression_sweep(
            args.model_path, args.data_dir, args.output_dir,
            max_samples=max_samples or 500,
            benchmarks=args.benchmarks,
        )
        return

    # Load model
    logger.info("Loading model...")
    model = LLaVATAPSModel(
        args.model_path,
        pruning_layers=args.pruning_layers,
        tcp_checkpoint=args.tcp_checkpoint,
        enable_selective_merge=args.enable_merge,
    )

    # Methods to compare (all use same keep_ratio for fair comparison)
    kr = args.keep_ratio
    methods_config = {
        "baseline": {},
        "taps_vlm": {},  # Uses adaptive progressive pruning
        "fastv": {"keep_ratio": kr},
        "random": {"keep_ratio": kr},
        "uniform": {"keep_ratio": kr},
        "tome": {"keep_ratio": kr},
        "cls_attention": {"keep_ratio": kr},
    }

    # Legacy POPE-only mode
    if args.pope_only:
        logger.info("Running in legacy POPE-only mode")
        from datasets import load_dataset
        ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(args.data_dir, "pope"))
        samples = [
            {"question": item["question"], "answer": item["answer"], "image": item["image"]}
            for item in ds["test"]
        ]
        if max_samples:
            samples = samples[:max_samples]
        logger.info(f"\nComparing {len(methods_config)} methods on {len(samples)} POPE samples")
        evaluate_sota_methods(model, samples, methods_config, args.output_dir)
        logger.info(f"\nResults saved to {args.output_dir}/")
        return

    # Full multi-benchmark mode
    logger.info(f"Benchmarks: {args.benchmarks}")
    logger.info(f"Max samples per benchmark: {max_samples or 'full test set'}")

    all_datasets = load_all_datasets(args.data_dir, max_samples, args.benchmarks)

    if not all_datasets:
        logger.error("No datasets loaded. Exiting.")
        return

    logger.info(f"\nComparing {len(methods_config)} methods across {len(all_datasets)} benchmarks")
    for bm, samps in all_datasets.items():
        logger.info(f"  {bm}: {len(samps)} samples")

    results = evaluate_sota_methods_all_benchmarks(
        model,
        all_datasets,
        methods_config,
        args.output_dir,
        latency_warmup=args.latency_warmup,
        latency_runs=args.latency_runs,
    )

    logger.info(f"\nAll results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
