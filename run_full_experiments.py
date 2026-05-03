"""
TAPS-VLM 完整实验套件
包含: 全量评估、效率分析、压缩率曲线、可视化
支持的Benchmark: POPE, TextVQA, GQA, MMBench, ScienceQA, MME
"""

import os
import sys
import json
import re
import time
import torch
import numpy as np
from collections import defaultdict
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import LLaVATAPSModel, VisualTokenCompressor

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class EfficiencyAnalyzer:
    """效率分析器: FLOPs、延迟、内存"""

    def __init__(self, model):
        self.model = model
        self.results = {}

    def measure_latency(self, image, question, method="none", num_runs=10, warmup=3):
        """测量推理延迟"""
        # Warmup
        for _ in range(warmup):
            if method == "none":
                self.model.generate_baseline(image, question, max_new_tokens=10)
            else:
                self.model.generate_with_compression(image, question, max_new_tokens=10)

        torch.cuda.synchronize()

        # Measure
        times = []
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()

            if method == "none":
                self.model.generate_baseline(image, question, max_new_tokens=10)
            else:
                self.model.generate_with_compression(image, question, max_new_tokens=10)

            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

        return {
            "mean_ms": np.mean(times),
            "std_ms": np.std(times),
            "min_ms": np.min(times),
            "max_ms": np.max(times)
        }

    def measure_memory(self, image, question, method="none"):
        """测量GPU内存使用"""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        initial_mem = torch.cuda.memory_allocated() / 1024**2  # MB

        if method == "none":
            self.model.generate_baseline(image, question, max_new_tokens=10)
        else:
            self.model.generate_with_compression(image, question, max_new_tokens=10)

        peak_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB

        return {
            "initial_mb": initial_mem,
            "peak_mb": peak_mem,
            "used_mb": peak_mem - initial_mem
        }

    def estimate_flops(self, num_visual_tokens, hidden_dim=4096, num_layers=32):
        """估算FLOPs (简化版)"""
        # Attention FLOPs: 4 * seq_len^2 * hidden_dim per layer
        # MLP FLOPs: 8 * seq_len * hidden_dim^2 per layer (with 4x expansion)

        seq_len = num_visual_tokens + 50  # visual + text tokens

        attn_flops = 4 * seq_len * seq_len * hidden_dim * num_layers
        mlp_flops = 8 * seq_len * hidden_dim * hidden_dim * num_layers

        total_flops = attn_flops + mlp_flops
        return {
            "total_gflops": total_flops / 1e9,
            "attn_gflops": attn_flops / 1e9,
            "mlp_gflops": mlp_flops / 1e9
        }


class CompressionRatioExperiment:
    """压缩率曲线实验"""

    def __init__(self, model):
        self.model = model

    def evaluate_at_ratio(self, samples, keep_ratio, num_samples=200):
        """在指定压缩率下评估"""
        correct = 0
        total = min(len(samples), num_samples)

        for sample in tqdm(samples[:total], desc=f"Ratio {keep_ratio:.0%}"):
            try:
                # 手动设置压缩率
                result = self._evaluate_with_ratio(sample, keep_ratio)

                pred = "yes" if "yes" in result.lower() else "no"
                gt = sample["answer"].lower().strip()
                if pred == gt:
                    correct += 1
            except Exception as e:
                continue

        return correct / max(total, 1) * 100

    def _evaluate_with_ratio(self, sample, keep_ratio):
        """使用指定压缩率评估"""
        inputs = self.model._prepare_inputs(sample["image"], sample["question"])

        with torch.no_grad():
            outputs = self.model.model(**inputs, output_attentions=True,
                                       output_hidden_states=True, return_dict=True)

        attentions = outputs.attentions
        hidden_states = outputs.hidden_states

        # Find visual tokens
        image_token_id = self.model.model.config.image_token_index
        img_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
        v_start = img_pos[0].item() if len(img_pos) > 0 else 5
        actual_num_visual = len(img_pos) if len(img_pos) > 0 else 576
        v_end = v_start + actual_num_visual

        full_embeds = hidden_states[0]
        visual_embeds = full_embeds[:, v_start:v_end, :]

        # Compute importance
        importance = self.model.compressor.compute_importance_from_attention(
            attentions, v_start, v_end, use_deep_guide=True, num_layers=4
        )

        # Apply compression at specified ratio
        keep_count = max(1, int(actual_num_visual * keep_ratio))
        merge_count = int(keep_count * 0.15)
        keep_count = keep_count - merge_count

        compressed = self.model.compressor.compress_tokens(
            visual_embeds, importance, keep_count, merge_count, "taps_vlm"
        )

        # Build compressed inputs
        pre = full_embeds[:, :v_start, :]
        post = full_embeds[:, v_end:, :]
        compressed_embeds = torch.cat([pre, compressed, post], dim=1)

        new_attention_mask = torch.ones(1, compressed_embeds.shape[1],
                                        device=self.model.device, dtype=torch.long)

        gen_outputs = self.model.model.generate(
            inputs_embeds=compressed_embeds,
            attention_mask=new_attention_mask,
            max_new_tokens=10,
            do_sample=False,
        )

        answer = self.model.processor.tokenizer.decode(gen_outputs[0], skip_special_tokens=True)
        return answer.strip()

    def run_compression_curve(self, samples, ratios=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], num_samples=200):
        """运行压缩率曲线实验"""
        results = {}

        for ratio in ratios:
            acc = self.evaluate_at_ratio(samples, ratio, num_samples)
            compression = (1 - ratio) * 100
            results[f"{ratio:.0%}"] = {
                "keep_ratio": ratio,
                "compression": compression,
                "accuracy": acc
            }
            logger.info(f"  Keep {ratio:.0%} -> Accuracy: {acc:.1f}%")

        return results


class Visualizer:
    """可视化分析"""

    def __init__(self, model, output_dir):
        self.model = model
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def visualize_attention_importance(self, image, question, save_name="attention_viz"):
        """可视化attention重要性热力图"""
        inputs = self.model._prepare_inputs(image, question)

        with torch.no_grad():
            outputs = self.model.model(**inputs, output_attentions=True,
                                       output_hidden_states=True, return_dict=True)

        attentions = outputs.attentions

        # Find visual tokens
        image_token_id = self.model.model.config.image_token_index
        img_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
        v_start = img_pos[0].item() if len(img_pos) > 0 else 5
        actual_num_visual = len(img_pos) if len(img_pos) > 0 else 576
        v_end = v_start + actual_num_visual

        # Compute importance
        importance = self.model.compressor.compute_importance_from_attention(
            attentions, v_start, v_end, use_deep_guide=True, num_layers=4
        )

        # Reshape to grid
        grid_size = int(np.sqrt(actual_num_visual))
        if grid_size * grid_size == actual_num_visual:
            importance_grid = importance[0].cpu().numpy().reshape(grid_size, grid_size)
        else:
            # Pad if needed
            importance_grid = importance[0].cpu().numpy()[:grid_size*grid_size].reshape(grid_size, grid_size)

        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original image
        if isinstance(image, Image.Image):
            axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')

        # Importance heatmap
        im = axes[1].imshow(importance_grid, cmap='hot', interpolation='nearest')
        axes[1].set_title("Token Importance (Deep Guide)")
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046)

        # Overlay
        if isinstance(image, Image.Image):
            img_resized = image.resize((grid_size, grid_size))
            axes[2].imshow(img_resized, alpha=0.7)
            axes[2].imshow(importance_grid, cmap='hot', alpha=0.5, interpolation='bilinear')
        axes[2].set_title("Importance Overlay")
        axes[2].axis('off')

        plt.suptitle(f"Q: {question[:60]}...")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f"{save_name}.png"), dpi=150, bbox_inches='tight')
        plt.close()

        return importance_grid

    def visualize_compression_comparison(self, image, question, save_name="compression_compare"):
        """可视化压缩前后对比"""
        inputs = self.model._prepare_inputs(image, question)

        with torch.no_grad():
            outputs = self.model.model(**inputs, output_attentions=True,
                                       output_hidden_states=True, return_dict=True)

        attentions = outputs.attentions
        hidden_states = outputs.hidden_states

        # Find visual tokens
        image_token_id = self.model.model.config.image_token_index
        img_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
        v_start = img_pos[0].item() if len(img_pos) > 0 else 5
        actual_num_visual = len(img_pos) if len(img_pos) > 0 else 576
        v_end = v_start + actual_num_visual

        full_embeds = hidden_states[0]
        visual_embeds = full_embeds[:, v_start:v_end, :]

        # Compute importance
        importance = self.model.compressor.compute_importance_from_attention(
            attentions, v_start, v_end, use_deep_guide=True, num_layers=4
        )

        # Get keep/merge/prune indices
        complexity = self.model.compressor.predict_complexity(question)
        keep_count, merge_count, prune_count = self.model.compressor.compute_adaptive_budget(
            complexity, actual_num_visual
        )

        sorted_indices = importance[0].argsort(descending=True)
        keep_idx = sorted_indices[:keep_count].cpu().numpy()
        merge_idx = sorted_indices[keep_count:keep_count+merge_count].cpu().numpy()
        prune_idx = sorted_indices[keep_count+merge_count:].cpu().numpy()

        # Create mask visualization
        grid_size = int(np.sqrt(actual_num_visual))
        mask = np.zeros(actual_num_visual)
        mask[keep_idx] = 2  # Keep = green
        mask[merge_idx] = 1  # Merge = yellow
        # Prune = 0 = red

        if grid_size * grid_size == actual_num_visual:
            mask_grid = mask.reshape(grid_size, grid_size)
        else:
            mask_grid = mask[:grid_size*grid_size].reshape(grid_size, grid_size)

        # Custom colormap: red (prune), yellow (merge), green (keep)
        from matplotlib.colors import ListedColormap
        colors = ['#ff4444', '#ffff44', '#44ff44']
        cmap = ListedColormap(colors)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original
        if isinstance(image, Image.Image):
            axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')

        # Token decision mask
        im = axes[1].imshow(mask_grid, cmap=cmap, vmin=0, vmax=2)
        axes[1].set_title(f"Token Decision\n(Keep:{keep_count}, Merge:{merge_count}, Prune:{prune_count})")
        axes[1].axis('off')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#44ff44', label=f'Keep ({keep_count})'),
            Patch(facecolor='#ffff44', label=f'Merge ({merge_count})'),
            Patch(facecolor='#ff4444', label=f'Prune ({prune_count})')
        ]
        axes[1].legend(handles=legend_elements, loc='upper right', fontsize=8)

        # Overlay on image
        if isinstance(image, Image.Image):
            img_resized = image.resize((grid_size * 10, grid_size * 10))
            axes[2].imshow(img_resized)

            # Upscale mask for overlay
            mask_upscaled = np.kron(mask_grid, np.ones((10, 10)))
            axes[2].imshow(mask_upscaled, cmap=cmap, alpha=0.4, vmin=0, vmax=2)
        axes[2].set_title("Decision Overlay")
        axes[2].axis('off')

        plt.suptitle(f"Q: {question[:50]}... | Complexity: {complexity:.2f}")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f"{save_name}.png"), dpi=150, bbox_inches='tight')
        plt.close()

        return {
            "keep_count": keep_count,
            "merge_count": merge_count,
            "prune_count": prune_count,
            "complexity": complexity
        }

    def plot_compression_curve(self, results, save_name="compression_curve"):
        """绘制压缩率曲线"""
        ratios = []
        accuracies = []
        compressions = []

        for key, data in results.items():
            ratios.append(data["keep_ratio"])
            accuracies.append(data["accuracy"])
            compressions.append(data["compression"])

        # Sort by ratio
        sorted_idx = np.argsort(ratios)
        ratios = [ratios[i] for i in sorted_idx]
        accuracies = [accuracies[i] for i in sorted_idx]
        compressions = [compressions[i] for i in sorted_idx]

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Plot accuracy vs keep ratio
        color = 'tab:blue'
        ax1.set_xlabel('Keep Ratio', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', color=color, fontsize=12)
        ax1.plot(ratios, accuracies, 'o-', color=color, linewidth=2, markersize=8, label='TAPS-VLM')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.set_ylim([50, 85])
        ax1.grid(True, alpha=0.3)

        # Add baseline reference
        ax1.axhline(y=79.6, color='green', linestyle='--', linewidth=2, label='Baseline (No Compression)')

        # Secondary x-axis for compression rate
        ax2 = ax1.twiny()
        ax2.set_xlabel('Compression Rate (%)', fontsize=12)
        ax2.set_xlim(ax1.get_xlim())
        compression_ticks = [f"{(1-r)*100:.0f}%" for r in ratios]
        ax2.set_xticks(ratios)
        ax2.set_xticklabels(compression_ticks)

        ax1.legend(loc='lower right', fontsize=10)
        plt.title('TAPS-VLM: Accuracy vs Compression Rate', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f"{save_name}.png"), dpi=150, bbox_inches='tight')
        plt.close()


# ---------------------------------------------------------------------------
# Helper: extract a single capital letter (A/B/C/D) from model output
# ---------------------------------------------------------------------------

def extract_choice(text):
    """Extract the first capital letter A-D from model output as the predicted choice.

    Handles formats such as:
      - "A"
      - "The answer is B."
      - "(C)"
      - "A. some explanation"
    Returns the letter string (e.g. "A") or "" if nothing found.
    """
    if not text:
        return ""
    text = text.strip()

    # 1) If the entire (stripped) answer is a single letter, return it directly
    if len(text) == 1 and text.upper() in "ABCD":
        return text.upper()

    # 2) Look for patterns like "(A)", "A.", "A)", "A,"
    match = re.search(r'\b([A-D])[.),:]\s', text)
    if match:
        return match.group(1)

    # 3) "The answer is X" pattern
    match = re.search(r'(?:answer|option)\s*(?:is|:)\s*([A-D])', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # 4) Fallback: first capital letter A-D that appears in the text
    match = re.search(r'([A-D])', text)
    if match:
        return match.group(1)

    return ""


# ---------------------------------------------------------------------------
# Existing evaluation functions
# ---------------------------------------------------------------------------

def evaluate_pope_full(model, samples, method="none", desc="POPE"):
    """POPE全量评估"""
    correct = 0
    total = len(samples)
    yes_pred = 0
    yes_gt = 0
    tp = 0

    for sample in tqdm(samples, desc=desc):
        try:
            prompt = sample["question"] + "\nAnswer yes or no."
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=5)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=5)
                answer = result["answer"] if isinstance(result, dict) else result

            pred = "yes" if "yes" in answer.lower() else "no"
            gt = sample["answer"].lower().strip()

            if pred == "yes":
                yes_pred += 1
            if gt == "yes":
                yes_gt += 1
            if pred == gt:
                correct += 1
                if pred == "yes":
                    tp += 1
        except Exception as e:
            continue

    accuracy = correct / max(total, 1) * 100
    precision = tp / max(yes_pred, 1) * 100
    recall = tp / max(yes_gt, 1) * 100
    f1 = 2 * precision * recall / max(precision + recall, 1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": total,
        "correct": correct
    }


def _vqa_accuracy(pred: str, gt_answers: list) -> float:
    """Standard VQA accuracy: min(#humans_that_gave_pred / 3, 1).

    For each prediction, we count how many of the 10 GT answers agree
    (standard VQA evaluation uses 10 answers, TextVQA may have fewer).
    """
    import re
    pred = re.sub(r"[.,;:!?\"'`]", " ", pred.lower()).strip()
    pred = re.sub(r"\s+", " ", pred)
    cleaned_gts = [re.sub(r"[.,;:!?\"'`]", " ", a.lower()).strip() for a in gt_answers]
    cleaned_gts = [re.sub(r"\s+", " ", a) for a in cleaned_gts]
    match_count = sum(1 for gt in cleaned_gts if pred == gt)
    return min(match_count / 3.0, 1.0)


def evaluate_textvqa_full(model, samples, method="none", desc="TextVQA"):
    """TextVQA评估 -- 使用标准 VQA accuracy + 短回答 prompt"""
    total_score = 0.0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            prompt = sample["question"] + "\nAnswer the question using a single word or phrase."
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=20)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=20)
                answer = result["answer"] if isinstance(result, dict) else result

            pred = answer.lower().strip()

            # TextVQA uses multiple ground truth answers
            if isinstance(sample["answer"], list):
                gt_answers = sample["answer"]
            else:
                gt_answers = [sample["answer"]]

            total_score += _vqa_accuracy(pred, gt_answers)
        except Exception as e:
            continue

    return {
        "accuracy": total_score / max(total, 1) * 100,
        "total": total,
        "correct": int(total_score)
    }


def _normalise_gqa_answer(text: str) -> str:
    """Normalise a GQA answer for soft matching.

    Strips punctuation, articles, extra whitespace and returns a lower-cased
    canonical form.  Handles common inflection differences (e.g. women/woman).
    """
    import re
    text = text.lower().strip()
    # Remove trailing punctuation and parenthetical junk (model sometimes outputs coords)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[.,;:!?\"'`]", " ", text)
    # Remove leading articles / filler
    text = re.sub(r"^(the |a |an |it is |there is |they are )", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Take first word/phrase (up to 3 words to handle e.g. "cutting board")
    words = text.split()
    if len(words) > 3:
        text = " ".join(words[:3])
    return text


def _gqa_answer_match(pred: str, gt: str) -> bool:
    """Check if predicted answer matches ground truth for GQA.

    Supports exact match, containment, and simple morphological variants.
    """
    if pred == gt:
        return True
    if gt in pred or pred in gt:
        return True
    # Handle singular/plural (woman/women, bus/buses, etc.)
    if pred + "s" == gt or pred + "es" == gt or gt + "s" == pred or gt + "es" == pred:
        return True
    if pred.rstrip("s") == gt.rstrip("s"):
        return True
    # Handle -ing / -ed variants
    if pred.rstrip("ing") == gt or gt.rstrip("ing") == pred:
        return True
    return False


def evaluate_gqa(model, samples, method="none", desc="GQA"):
    """GQA评估 -- 使用短回答 prompt + 宽松匹配"""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            prompt = sample["question"] + "\nAnswer the question using a single word or phrase."
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=10)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=10)
                answer = result["answer"] if isinstance(result, dict) else result

            pred = _normalise_gqa_answer(answer)
            gt = _normalise_gqa_answer(sample["answer"])

            if _gqa_answer_match(pred, gt):
                correct += 1
        except Exception as e:
            continue

    return {
        "accuracy": correct / max(total, 1) * 100,
        "total": total,
        "correct": correct
    }


# ---------------------------------------------------------------------------
# New evaluation functions: MMBench, ScienceQA, MME
# ---------------------------------------------------------------------------

def evaluate_mmbench(model, samples, method="none", desc="MMBench"):
    """MMBench评估 -- 多选题 (A/B/C/D), 提取字母与ground truth比较"""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            # Build prompt with choices
            choices = sample["choices"]  # list of choice strings
            choices_str = "\n".join([f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)])
            prompt = f"{sample['question']}\n{choices_str}\nAnswer with the option's letter."

            # Generate
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=5)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=5)
                answer = result["answer"] if isinstance(result, dict) else result

            # Extract answer letter and compare to ground truth
            pred = extract_choice(answer)
            gt = sample["answer"]  # expected to be a letter like "A", "B", ...

            if pred == gt:
                correct += 1
        except Exception as e:
            continue

    return {
        "accuracy": correct / max(total, 1) * 100,
        "total": total,
        "correct": correct
    }


def evaluate_scienceqa(model, samples, method="none", desc="ScienceQA"):
    """ScienceQA评估 -- 多选题，可能包含context/hint/lecture"""
    correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            # Build prompt: optionally include context (hint / lecture)
            prompt_parts = []

            if sample.get("context") and sample["context"].strip():
                prompt_parts.append(f"Context: {sample['context']}")

            if sample.get("lecture") and sample["lecture"].strip():
                prompt_parts.append(f"Lecture: {sample['lecture']}")

            prompt_parts.append(sample["question"])

            # Add choices
            choices = sample["choices"]
            choices_str = "\n".join([f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)])
            prompt_parts.append(choices_str)
            prompt_parts.append("Answer with the option's letter.")

            prompt = "\n".join(prompt_parts)

            # Generate
            if method == "none":
                answer = model.generate_baseline(sample["image"], prompt, max_new_tokens=5)
            else:
                result = model.generate_with_compression(sample["image"], prompt, max_new_tokens=5)
                answer = result["answer"] if isinstance(result, dict) else result

            # Extract answer letter and compare to ground truth
            pred = extract_choice(answer)
            gt = sample["answer"]  # letter string, e.g. "A"

            if pred == gt:
                correct += 1
        except Exception as e:
            continue

    return {
        "accuracy": correct / max(total, 1) * 100,
        "total": total,
        "correct": correct
    }


def evaluate_mme(model, samples, method="none", desc="MME"):
    """MME评估 -- Yes/No 问题, 按子类别计算 perception / cognition 得分.

    MME scoring protocol (per sub-category):
      accuracy+ = (num correct when gt=yes) / (num samples where gt=yes)
      accuracy- = (num correct when gt=no)  / (num samples where gt=no)
      sub_score = (accuracy+ + accuracy-) * num_pairs
      where num_pairs = num_samples_in_category / 2  (each image has one yes + one no)

    Total perception score = sum of sub_scores for perception categories
    Total cognition score  = sum of sub_scores for cognition categories
    Total score = perception + cognition

    Returns a dict with per-category breakdown, perception_score, cognition_score, total_score,
    and an overall accuracy for compatibility with the summary display.
    """

    # MME perception subcategories and cognition subcategories
    PERCEPTION_CATEGORIES = {
        "existence", "count", "position", "color", "posters", "celebrity",
        "scene", "landmark", "artwork", "OCR"
    }
    COGNITION_CATEGORIES = {
        "commonsense_reasoning", "numerical_calculation", "text_translation",
        "code_reasoning"
    }

    # Accumulators per category: {cat: {"yes_correct": int, "yes_total": int,
    #                                    "no_correct": int, "no_total": int}}
    cat_stats = defaultdict(lambda: {"yes_correct": 0, "yes_total": 0,
                                      "no_correct": 0, "no_total": 0})
    overall_correct = 0
    total = len(samples)

    for sample in tqdm(samples, desc=desc):
        try:
            question = sample["question"]

            if method == "none":
                answer = model.generate_baseline(sample["image"], question, max_new_tokens=10)
            else:
                result = model.generate_with_compression(sample["image"], question, max_new_tokens=10)
                answer = result["answer"] if isinstance(result, dict) else result

            # Extract yes/no prediction
            answer_lower = answer.lower().strip()
            if "yes" in answer_lower:
                pred = "yes"
            elif "no" in answer_lower:
                pred = "no"
            else:
                # Fallback: check first word
                first_word = answer_lower.split()[0] if answer_lower else ""
                pred = "yes" if first_word == "yes" else "no"

            gt = sample["answer"].lower().strip()
            category = sample.get("category", "unknown")

            is_correct = (pred == gt)
            if is_correct:
                overall_correct += 1

            if gt == "yes":
                cat_stats[category]["yes_total"] += 1
                if is_correct:
                    cat_stats[category]["yes_correct"] += 1
            else:
                cat_stats[category]["no_total"] += 1
                if is_correct:
                    cat_stats[category]["no_correct"] += 1

        except Exception as e:
            continue

    # Compute per-category scores
    category_scores = {}
    perception_score = 0.0
    cognition_score = 0.0

    for cat, stats in cat_stats.items():
        yes_total = stats["yes_total"]
        no_total = stats["no_total"]
        yes_acc = stats["yes_correct"] / max(yes_total, 1)
        no_acc = stats["no_correct"] / max(no_total, 1)

        # num_pairs: each image contributes one yes + one no question
        num_samples_cat = yes_total + no_total
        num_pairs = num_samples_cat / 2.0

        # Sub-score = (accuracy+ + accuracy-) * num_pairs
        # This is equivalent to: sum(acc * 2 * num_samples_per_cat) in the original formulation
        sub_score = (yes_acc + no_acc) * num_pairs

        category_scores[cat] = {
            "yes_accuracy": yes_acc * 100,
            "no_accuracy": no_acc * 100,
            "num_samples": num_samples_cat,
            "score": sub_score
        }

        # Accumulate into perception / cognition
        if cat in PERCEPTION_CATEGORIES:
            perception_score += sub_score
        elif cat in COGNITION_CATEGORIES:
            cognition_score += sub_score
        else:
            # Unknown category: add to perception by default
            perception_score += sub_score

    total_score = perception_score + cognition_score
    overall_accuracy = overall_correct / max(total, 1) * 100

    return {
        "accuracy": overall_accuracy,
        "total": total,
        "correct": overall_correct,
        "perception_score": perception_score,
        "cognition_score": cognition_score,
        "total_score": total_score,
        "category_scores": category_scores
    }


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_datasets(data_dir, max_samples=None):
    """加载所有数据集 (POPE, TextVQA, GQA, MMBench, ScienceQA, MME)"""
    from datasets import load_dataset

    datasets = {}

    # -----------------------------------------------------------------------
    # POPE - 全量
    # -----------------------------------------------------------------------
    logger.info("Loading POPE...")
    try:
        pope_ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
        pope_samples = [{"question": item["question"], "answer": item["answer"], "image": item["image"]}
                        for item in pope_ds["test"]]
        if max_samples:
            pope_samples = pope_samples[:max_samples]
        datasets["pope"] = pope_samples
        logger.info(f"  Loaded {len(pope_samples)} POPE samples")
    except Exception as e:
        logger.warning(f"  Failed to load POPE: {e}")

    # -----------------------------------------------------------------------
    # TextVQA - 全量
    # -----------------------------------------------------------------------
    logger.info("Loading TextVQA...")
    try:
        textvqa_ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
        textvqa_samples = [{"question": item["question"], "answer": item["answers"], "image": item["image"]}
                           for item in textvqa_ds["validation"]]
        if max_samples:
            textvqa_samples = textvqa_samples[:max_samples]
        datasets["textvqa"] = textvqa_samples
        logger.info(f"  Loaded {len(textvqa_samples)} TextVQA samples")
    except Exception as e:
        logger.warning(f"  Failed to load TextVQA: {e}")

    # -----------------------------------------------------------------------
    # GQA
    # -----------------------------------------------------------------------
    # The lmms-lab/GQA dataset stores images and questions in separate configs:
    #   - "testdev_balanced_images"       -> columns: id, image  (398 unique images)
    #   - "testdev_balanced_instructions" -> columns: id, imageId, question, answer, ...  (12578 QA pairs)
    # We load both and merge on imageId == image id.
    logger.info("Loading GQA...")
    try:
        gqa_cache = os.path.join(data_dir, "gqa")
        # 1) Load questions / instructions
        gqa_instructions = load_dataset(
            "lmms-lab/GQA", "testdev_balanced_instructions",
            cache_dir=gqa_cache,
        )["testdev"]
        # 2) Load images
        gqa_images_ds = load_dataset(
            "lmms-lab/GQA", "testdev_balanced_images",
            cache_dir=gqa_cache,
        )["testdev"]
        # 3) Build image lookup: image_id -> PIL image
        image_lookup = {item["id"]: item["image"] for item in gqa_images_ds}
        # 4) Merge: attach the correct image to each QA pair via imageId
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
            logger.info(f"  GQA: skipped {skipped} questions whose imageId was not in the images split")
        if max_samples:
            gqa_samples = gqa_samples[:max_samples]
        datasets["gqa"] = gqa_samples
        logger.info(f"  Loaded {len(gqa_samples)} GQA samples")
    except Exception as e:
        logger.warning(f"  Failed to load GQA: {e}")

    # -----------------------------------------------------------------------
    # MMBench
    # -----------------------------------------------------------------------
    logger.info("Loading MMBench...")
    try:
        mmbench_ds = load_dataset("lmms-lab/MMBench", "en",
                                  cache_dir=os.path.join(data_dir, "mmbench"))
        # Try to use 'dev' split; fall back to first available split
        if "dev" in mmbench_ds:
            mmbench_split = mmbench_ds["dev"]
        elif "test" in mmbench_ds:
            mmbench_split = mmbench_ds["test"]
        else:
            mmbench_split = mmbench_ds[list(mmbench_ds.keys())[0]]

        mmbench_samples = []
        for item in mmbench_split:
            # Build choices list from individual option columns (A, B, C, D)
            choices = []
            for opt_key in ["A", "B", "C", "D"]:
                if opt_key in item and item[opt_key] is not None and str(item[opt_key]).strip():
                    choices.append(str(item[opt_key]))

            # Determine ground-truth letter
            gt_answer = item.get("answer", item.get("Answer", ""))
            if isinstance(gt_answer, int):
                gt_answer = chr(65 + gt_answer)  # 0 -> A, 1 -> B, ...
            gt_answer = str(gt_answer).strip().upper()

            # Require image and at least 2 choices
            if item.get("image") is not None and len(choices) >= 2:
                mmbench_samples.append({
                    "question": item.get("question", item.get("Question", "")),
                    "choices": choices,
                    "answer": gt_answer,
                    "image": item["image"]
                })

        if max_samples:
            mmbench_samples = mmbench_samples[:max_samples]
        datasets["mmbench"] = mmbench_samples
        logger.info(f"  Loaded {len(mmbench_samples)} MMBench samples")
    except Exception as e:
        logger.warning(f"  Failed to load MMBench: {e}")

    # -----------------------------------------------------------------------
    # ScienceQA (image subset only)
    # -----------------------------------------------------------------------
    logger.info("Loading ScienceQA...")
    try:
        sciqa_ds = load_dataset("derek-thomas/ScienceQA",
                                cache_dir=os.path.join(data_dir, "scienceqa"))
        # Use 'test' split; fall back to first available
        if "test" in sciqa_ds:
            sciqa_split = sciqa_ds["test"]
        elif "validation" in sciqa_ds:
            sciqa_split = sciqa_ds["validation"]
        else:
            sciqa_split = sciqa_ds[list(sciqa_ds.keys())[0]]

        sciqa_samples = []
        for item in sciqa_split:
            # Only keep samples that have an image
            has_image = item.get("image") is not None
            if not has_image:
                continue

            choices = item.get("choices", [])
            gt_idx = item.get("answer", None)

            # Convert integer answer index to letter
            if isinstance(gt_idx, int) and 0 <= gt_idx < len(choices):
                gt_letter = chr(65 + gt_idx)
            elif isinstance(gt_idx, str) and gt_idx.strip().upper() in "ABCDEFGH":
                gt_letter = gt_idx.strip().upper()
            else:
                continue  # skip if we cannot determine ground truth

            sciqa_samples.append({
                "question": item.get("question", ""),
                "choices": choices,
                "answer": gt_letter,
                "image": item["image"],
                "context": item.get("hint", ""),
                "lecture": item.get("lecture", ""),
            })

        if max_samples:
            sciqa_samples = sciqa_samples[:max_samples]
        datasets["scienceqa"] = sciqa_samples
        logger.info(f"  Loaded {len(sciqa_samples)} ScienceQA samples (with image)")
    except Exception as e:
        logger.warning(f"  Failed to load ScienceQA: {e}")

    # -----------------------------------------------------------------------
    # MME
    # -----------------------------------------------------------------------
    logger.info("Loading MME...")
    try:
        mme_ds = load_dataset("lmms-lab/MME",
                              cache_dir=os.path.join(data_dir, "mme"))
        # Try 'test' split; fall back to first available
        if "test" in mme_ds:
            mme_split = mme_ds["test"]
        else:
            mme_split = mme_ds[list(mme_ds.keys())[0]]

        mme_samples = []
        for item in mme_split:
            if item.get("image") is None:
                continue

            # Determine category (field name may vary)
            category = (item.get("category", "")
                        or item.get("task", "")
                        or item.get("subcategory", "unknown"))

            # Normalise the ground-truth answer to "yes" / "no"
            raw_answer = str(item.get("answer", "")).strip().lower()
            if raw_answer in ("yes", "no"):
                gt = raw_answer
            elif raw_answer in ("1", "true"):
                gt = "yes"
            elif raw_answer in ("0", "false"):
                gt = "no"
            else:
                gt = raw_answer  # keep as-is; evaluation will still attempt matching

            mme_samples.append({
                "question": item.get("question", ""),
                "answer": gt,
                "image": item["image"],
                "category": category,
            })

        if max_samples:
            mme_samples = mme_samples[:max_samples]
        datasets["mme"] = mme_samples
        logger.info(f"  Loaded {len(mme_samples)} MME samples")
    except Exception as e:
        logger.warning(f"  Failed to load MME: {e}")

    return datasets


# ---------------------------------------------------------------------------
# Evaluation dispatcher -- maps dataset name to the correct eval function
# ---------------------------------------------------------------------------

EVAL_DISPATCH = {
    "pope": evaluate_pope_full,
    "textvqa": evaluate_textvqa_full,
    "gqa": evaluate_gqa,
    "mmbench": evaluate_mmbench,
    "scienceqa": evaluate_scienceqa,
    "mme": evaluate_mme,
}


# ---------------------------------------------------------------------------
# Experiment runners (unchanged)
# ---------------------------------------------------------------------------

def run_efficiency_analysis(model, samples, output_dir):
    """运行效率分析"""
    logger.info("\n" + "="*60)
    logger.info("Running Efficiency Analysis")
    logger.info("="*60)

    analyzer = EfficiencyAnalyzer(model)
    results = {}

    # Use first sample for efficiency testing
    sample = samples[0]

    # Test baseline
    logger.info("\nMeasuring Baseline...")
    baseline_latency = analyzer.measure_latency(sample["image"], sample["question"], "none", num_runs=10)
    baseline_memory = analyzer.measure_memory(sample["image"], sample["question"], "none")
    baseline_flops = analyzer.estimate_flops(576)

    results["baseline"] = {
        "latency": baseline_latency,
        "memory": baseline_memory,
        "flops": baseline_flops,
        "tokens": 576
    }
    logger.info(f"  Latency: {baseline_latency['mean_ms']:.1f}ms, Memory: {baseline_memory['peak_mb']:.0f}MB")

    # Test TAPS-VLM
    logger.info("\nMeasuring TAPS-VLM...")
    taps_latency = analyzer.measure_latency(sample["image"], sample["question"], "taps_vlm", num_runs=10)
    taps_memory = analyzer.measure_memory(sample["image"], sample["question"], "taps_vlm")
    taps_flops = analyzer.estimate_flops(244)  # Average tokens

    results["taps_vlm"] = {
        "latency": taps_latency,
        "memory": taps_memory,
        "flops": taps_flops,
        "tokens": 244
    }
    logger.info(f"  Latency: {taps_latency['mean_ms']:.1f}ms, Memory: {taps_memory['peak_mb']:.0f}MB")

    # Calculate speedup
    speedup = baseline_latency["mean_ms"] / taps_latency["mean_ms"]
    memory_reduction = (1 - taps_memory["peak_mb"] / baseline_memory["peak_mb"]) * 100
    flops_reduction = (1 - taps_flops["total_gflops"] / baseline_flops["total_gflops"]) * 100

    results["comparison"] = {
        "speedup": speedup,
        "memory_reduction_pct": memory_reduction,
        "flops_reduction_pct": flops_reduction
    }

    logger.info(f"\nEfficiency Gains:")
    logger.info(f"  Speedup: {speedup:.2f}x")
    logger.info(f"  Memory Reduction: {memory_reduction:.1f}%")
    logger.info(f"  FLOPs Reduction: {flops_reduction:.1f}%")

    # Save results
    with open(os.path.join(output_dir, "efficiency_analysis.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_compression_curve(model, samples, output_dir, num_samples=300):
    """运行压缩率曲线实验"""
    logger.info("\n" + "="*60)
    logger.info("Running Compression Ratio Curve Experiment")
    logger.info("="*60)

    exp = CompressionRatioExperiment(model)
    ratios = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    results = exp.run_compression_curve(samples, ratios, num_samples)

    # Save results
    with open(os.path.join(output_dir, "compression_curve.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plot curve
    viz = Visualizer(model, output_dir)
    viz.plot_compression_curve(results)

    return results


def run_visualizations(model, samples, output_dir, num_viz=10):
    """运行可视化分析"""
    logger.info("\n" + "="*60)
    logger.info("Running Visualizations")
    logger.info("="*60)

    viz = Visualizer(model, os.path.join(output_dir, "visualizations"))

    for i, sample in enumerate(samples[:num_viz]):
        logger.info(f"  Visualizing sample {i+1}/{num_viz}...")
        try:
            viz.visualize_attention_importance(
                sample["image"], sample["question"],
                save_name=f"attention_{i}"
            )
            viz.visualize_compression_comparison(
                sample["image"], sample["question"],
                save_name=f"compression_{i}"
            )
        except Exception as e:
            logger.warning(f"  Failed: {e}")

    logger.info(f"  Visualizations saved to {output_dir}/visualizations/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./experiments/full")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples per dataset (None=full)")
    parser.add_argument("--run_efficiency", action="store_true", default=True)
    parser.add_argument("--run_curve", action="store_true", default=True)
    parser.add_argument("--run_viz", action="store_true", default=True)
    parser.add_argument("--run_eval", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Setup logging to file
    fh = logging.FileHandler(os.path.join(args.output_dir, "experiment_log.txt"))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    logger.info(f"Starting Full Experiments at {datetime.now()}")
    logger.info(f"Output directory: {args.output_dir}")

    # Load model
    logger.info("\nLoading model...")
    model = LLaVATAPSModel(args.model_path)

    # Load datasets
    logger.info("\nLoading datasets...")
    datasets = load_datasets(args.data_dir, args.max_samples)

    results = {}

    # 1. Efficiency Analysis
    if args.run_efficiency and "pope" in datasets:
        results["efficiency"] = run_efficiency_analysis(
            model, datasets["pope"], args.output_dir
        )

    # 2. Compression Ratio Curve
    if args.run_curve and "pope" in datasets:
        results["compression_curve"] = run_compression_curve(
            model, datasets["pope"], args.output_dir, num_samples=300
        )

    # 3. Visualizations
    if args.run_viz and "pope" in datasets:
        run_visualizations(model, datasets["pope"], args.output_dir, num_viz=10)

    # 4. Full Evaluation (all 6 benchmarks)
    if args.run_eval:
        logger.info("\n" + "="*60)
        logger.info("Running Full Dataset Evaluation")
        logger.info("="*60)

        eval_results = {}

        for dataset_name, samples in datasets.items():
            logger.info(f"\n--- Evaluating {dataset_name.upper()} ({len(samples)} samples) ---")

            eval_fn = EVAL_DISPATCH.get(dataset_name)
            if eval_fn is None:
                logger.warning(f"  No evaluation function for dataset '{dataset_name}', skipping.")
                continue

            eval_results[dataset_name] = {}

            # Baseline
            logger.info(f"  Method: baseline")
            res = eval_fn(model, samples, "none", f"{dataset_name}/baseline")
            eval_results[dataset_name]["baseline"] = res
            _log_result(dataset_name, "baseline", res)

            # TAPS-VLM
            logger.info(f"  Method: taps_vlm")
            res = eval_fn(model, samples, "taps_vlm", f"{dataset_name}/taps_vlm")
            eval_results[dataset_name]["taps_vlm"] = res
            _log_result(dataset_name, "taps_vlm", res)

        results["evaluation"] = eval_results

    # Save all results
    with open(os.path.join(args.output_dir, "full_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("EXPERIMENT SUMMARY")
    logger.info("="*60)

    if "efficiency" in results:
        eff = results["efficiency"]["comparison"]
        logger.info(f"\nEfficiency:")
        logger.info(f"  Speedup: {eff['speedup']:.2f}x")
        logger.info(f"  Memory Reduction: {eff['memory_reduction_pct']:.1f}%")
        logger.info(f"  FLOPs Reduction: {eff['flops_reduction_pct']:.1f}%")

    if "evaluation" in results:
        logger.info(f"\nBenchmark Results (6 benchmarks):")
        logger.info(f"  {'Dataset':<12} {'Baseline':>12} {'TAPS-VLM':>12} {'Delta':>10} {'Metric':>12}")
        logger.info(f"  {'-'*58}")

        for ds, methods in results["evaluation"].items():
            baseline_res = methods.get("baseline", {})
            taps_res = methods.get("taps_vlm", {})

            # For MME, the primary metric is total_score rather than accuracy
            if ds == "mme":
                baseline_val = baseline_res.get("total_score", 0)
                taps_val = taps_res.get("total_score", 0)
                delta = taps_val - baseline_val
                metric_name = "total_score"
                logger.info(f"  {ds:<12} {baseline_val:>12.1f} {taps_val:>12.1f} {delta:>+10.1f} {metric_name:>12}")
                # Also log perception / cognition breakdown
                bp = baseline_res.get("perception_score", 0)
                tp = taps_res.get("perception_score", 0)
                bc = baseline_res.get("cognition_score", 0)
                tc = taps_res.get("cognition_score", 0)
                logger.info(f"    {'perception':<10} {bp:>12.1f} {tp:>12.1f} {tp - bp:>+10.1f}")
                logger.info(f"    {'cognition':<10} {bc:>12.1f} {tc:>12.1f} {tc - bc:>+10.1f}")
            else:
                baseline_acc = baseline_res.get("accuracy", 0)
                taps_acc = taps_res.get("accuracy", 0)
                delta = taps_acc - baseline_acc
                metric_name = "accuracy%"
                logger.info(f"  {ds:<12} {baseline_acc:>11.1f}% {taps_acc:>11.1f}% {delta:>+10.1f} {metric_name:>12}")

    logger.info(f"\nResults saved to {args.output_dir}/")
    logger.info(f"Finished at {datetime.now()}")


def _log_result(dataset_name, method_name, res):
    """Helper to log evaluation results for a single method on a dataset."""
    if dataset_name == "mme":
        logger.info(f"    Accuracy: {res['accuracy']:.1f}% | "
                     f"Perception: {res['perception_score']:.1f} | "
                     f"Cognition: {res['cognition_score']:.1f} | "
                     f"Total Score: {res['total_score']:.1f}")
    elif dataset_name == "pope":
        logger.info(f"    Accuracy: {res['accuracy']:.1f}% | "
                     f"F1: {res.get('f1', 0):.1f}%")
    else:
        logger.info(f"    Accuracy: {res['accuracy']:.1f}%")


if __name__ == "__main__":
    main()
