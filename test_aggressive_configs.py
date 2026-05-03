"""
Quick diagnostic: test more aggressive pruning configurations on 100 POPE samples.
Goal: find a config that keeps 40-55% tokens with <2% accuracy drop.
"""
import os, sys, json, torch, time
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner, complexity_to_schedule,
    compute_importance_from_attention, keyword_predict_complexity,
)

MODEL_PATH = "/root/autodl-tmp/0205llm/TAPS-VLM/models/llava-hf/llava-1.5-7b-hf"
DATA_DIR = "/root/autodl-tmp/0205llm/TAPS-VLM/data"
MAX_SAMPLES = 100


def load_pope_samples(data_dir, max_samples=100):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
    samples = [
        {"question": item["question"], "answer": item["answer"], "image": item["image"]}
        for item in ds["test"]
    ]
    return samples[:max_samples]


def evaluate_config(model_obj, samples, schedule_fn, config_name):
    """Evaluate a specific pruning schedule configuration."""
    correct = 0
    total = 0
    token_counts = []
    errors = 0

    for item in tqdm(samples, desc=config_name, ncols=80):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image):
                continue
            image = image.convert("RGB")
            prompt = item["question"]
            label = str(item["answer"]).strip().lower()

            # Prepare inputs
            inputs = model_obj._prepare_inputs(image, prompt)
            v_start, v_end, actual_num_visual = model_obj._find_visual_range(inputs["input_ids"])

            # Get embeddings + ViT importance
            inputs_embeds, vit_importance = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)

            # Get complexity and schedule from the custom function
            complexity = model_obj.pruner.predict_complexity(prompt, None)
            schedule = schedule_fn(complexity, actual_num_visual)

            # Attention mask
            attention_mask = torch.ones(
                inputs_embeds.shape[0], inputs_embeds.shape[1],
                device=model_obj.device, dtype=torch.long,
            )

            # Create a temporary pruner with the right pruning layers
            pruning_layers = sorted(schedule.keys())
            temp_pruner = ProgressivePruner(
                pruning_layers=pruning_layers,
                tcp_module=model_obj.pruner.tcp_module,
                importance_momentum=model_obj.pruner.importance_momentum,
                importance_sample_layers=model_obj.pruner.importance_sample_layers,
            )

            # Progressive prefill
            past_key_values, hidden_states, position_ids, stats = temp_pruner.prefill(
                model_obj.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
                vit_importance=vit_importance,
            )

            # Get final token count
            final_v_count = schedule[max(schedule.keys())]
            token_counts.append(final_v_count)

            # Generate
            eos_token_id = model_obj.processor.tokenizer.eos_token_id or 2
            generated_ids = temp_pruner.generate(
                model_obj.model, past_key_values, hidden_states, position_ids,
                max_new_tokens=32, eos_token_id=eos_token_id,
            )
            answer = model_obj.processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip().lower()

            # Check correctness
            pred = "yes" if "yes" in answer else "no"
            if pred == label:
                correct += 1
            total += 1

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  Error: {e}")
            continue

    acc = correct / max(total, 1) * 100
    avg_tokens = np.mean(token_counts) if token_counts else 0
    retention = avg_tokens / 576 * 100
    print(f"  {config_name}: Acc={acc:.1f}% | Tokens={avg_tokens:.0f} | "
          f"Retention={retention:.0f}% | N={total} | Err={errors}")
    return acc, avg_tokens


# Define schedule configurations to test
def make_schedule_fn(config):
    """Create a schedule function from a config dict."""
    def fn(complexity, num_visual=576):
        schedule = {}
        for layer, (low, high) in config.items():
            keep = int(num_visual * (low + (high - low) * complexity))
            schedule[layer] = max(1, keep)
        # Ensure monotonic decreasing
        prev = num_visual
        for layer in sorted(schedule.keys()):
            schedule[layer] = min(schedule[layer], prev)
            prev = schedule[layer]
        return schedule
    return fn


CONFIGS = {
    # Current v4 (reference)
    "A_v4_current": {
        16: (0.88, 0.96),  # ~507-553
        24: (0.65, 0.90),  # ~374-518
    },
    # More aggressive at layer 24
    "B_aggr_L24": {
        16: (0.85, 0.93),  # ~490-536
        24: (0.45, 0.70),  # ~259-403
    },
    # Three-stage pruning
    "C_three_stage": {
        16: (0.88, 0.95),  # ~507-547
        20: (0.70, 0.85),  # ~403-490
        24: (0.45, 0.65),  # ~259-374
    },
    # Four-stage with deeper pruning
    "D_four_stage": {
        16: (0.90, 0.96),  # ~518-553
        20: (0.75, 0.88),  # ~432-507
        24: (0.55, 0.75),  # ~317-432
        28: (0.38, 0.58),  # ~219-334
    },
    # Single aggressive at L24
    "E_single_L24_aggr": {
        24: (0.40, 0.65),  # ~230-374
    },
    # Two-stage: L20 + L28 (skip L24)
    "F_L20_L28": {
        20: (0.80, 0.92),  # ~461-530
        28: (0.40, 0.60),  # ~230-346
    },
    # Three-stage with very late start
    "G_late_three": {
        20: (0.85, 0.93),  # ~490-536
        24: (0.65, 0.80),  # ~374-461
        28: (0.42, 0.60),  # ~242-346
    },
}


if __name__ == "__main__":
    print("=" * 70)
    print("TAPS-VLM Aggressive Compression Diagnostic")
    print("=" * 70)

    # Load model
    print("\nLoading model...")
    model_obj = LLaVATAPSModel(
        model_path=MODEL_PATH,
        method="taps_vlm",
    )

    # Load POPE samples
    print(f"\nLoading {MAX_SAMPLES} POPE samples...")
    samples = load_pope_samples(DATA_DIR, MAX_SAMPLES)
    print(f"Loaded {len(samples)} samples")

    # First run baseline
    print("\n--- Baseline (no pruning) ---")
    correct = 0
    total = 0
    for item in tqdm(samples, desc="Baseline", ncols=80):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image):
                continue
            image = image.convert("RGB")
            prompt = item["question"]
            label = str(item["answer"]).strip().lower()

            answer = model_obj.generate_baseline(image, prompt, max_new_tokens=32).lower()
            pred = "yes" if "yes" in answer else "no"
            if pred == label:
                correct += 1
            total += 1
        except Exception as e:
            print(f"  Baseline error: {e}")
            continue

    baseline_acc = correct / max(total, 1) * 100
    print(f"  Baseline: Acc={baseline_acc:.1f}% | Tokens=576 | N={total}")

    # Test each config
    print("\n--- Pruning Configurations ---")
    results = {}
    for name, config in CONFIGS.items():
        schedule_fn = make_schedule_fn(config)
        acc, avg_tokens = evaluate_config(model_obj, samples, schedule_fn, name)
        results[name] = {"acc": acc, "tokens": avg_tokens, "retention": avg_tokens / 576 * 100}

    # Summary table
    print("\n" + "=" * 70)
    print(f"{'Config':<25} | {'Acc':>6} | {'Tokens':>7} | {'Ret%':>5} | {'Δ Acc':>6}")
    print("-" * 70)
    print(f"{'Baseline':<25} | {baseline_acc:>5.1f}% | {'576':>7} | {'100':>4}% | {'+0.0':>6}")
    for name, r in sorted(results.items(), key=lambda x: -x[1]['acc']):
        delta = r['acc'] - baseline_acc
        print(f"{name:<25} | {r['acc']:>5.1f}% | {r['tokens']:>6.0f} | {r['retention']:>4.0f}% | {delta:>+5.1f}%")
    print("=" * 70)
