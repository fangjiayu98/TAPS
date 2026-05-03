"""
Test top aggressive configs on 100 TextVQA samples.
TextVQA requires fine-grained text reading — harder than POPE.
"""
import os, sys, json, torch, time
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner, complexity_to_schedule,
    keyword_predict_complexity,
)

MODEL_PATH = "/root/autodl-tmp/0205llm/TAPS-VLM/models/llava-hf/llava-1.5-7b-hf"
DATA_DIR = "/root/autodl-tmp/0205llm/TAPS-VLM/data"
MAX_SAMPLES = 100


def load_textvqa_samples(data_dir, max_samples=100):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
    samples = [
        {"question": item["question"], "answers": item["answers"], "image": item["image"]}
        for item in ds["validation"]
    ]
    return samples[:max_samples]


def textvqa_accuracy(pred: str, answers) -> float:
    """Compute TextVQA accuracy (soft match)."""
    pred_clean = pred.strip().lower()
    if isinstance(answers, list):
        answer_list = [str(a).strip().lower() for a in answers]
    else:
        answer_list = [str(answers).strip().lower()]
    for ans in answer_list:
        if ans in pred_clean or pred_clean in ans:
            return 1.0
    return 0.0


def make_schedule_fn(config):
    def fn(complexity, num_visual=576):
        schedule = {}
        for layer, (low, high) in config.items():
            keep = int(num_visual * (low + (high - low) * complexity))
            schedule[layer] = max(1, keep)
        prev = num_visual
        for layer in sorted(schedule.keys()):
            schedule[layer] = min(schedule[layer], prev)
            prev = schedule[layer]
        return schedule
    return fn


def evaluate_config(model_obj, samples, schedule_fn, config_name):
    correct = 0.0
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
            answers = item["answers"]

            inputs = model_obj._prepare_inputs(image, prompt)
            v_start, v_end, actual_num_visual = model_obj._find_visual_range(inputs["input_ids"])
            inputs_embeds, vit_importance = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)

            complexity = model_obj.pruner.predict_complexity(prompt, None)
            schedule = schedule_fn(complexity, actual_num_visual)

            attention_mask = torch.ones(
                inputs_embeds.shape[0], inputs_embeds.shape[1],
                device=model_obj.device, dtype=torch.long,
            )

            pruning_layers = sorted(schedule.keys())
            temp_pruner = ProgressivePruner(
                pruning_layers=pruning_layers,
                tcp_module=model_obj.pruner.tcp_module,
                importance_momentum=model_obj.pruner.importance_momentum,
                importance_sample_layers=model_obj.pruner.importance_sample_layers,
            )

            past_key_values, hidden_states, position_ids, stats = temp_pruner.prefill(
                model_obj.model, inputs_embeds, v_start, v_end, schedule, attention_mask,
                vit_importance=vit_importance,
            )

            final_v_count = schedule[max(schedule.keys())]
            token_counts.append(final_v_count)

            eos_token_id = model_obj.processor.tokenizer.eos_token_id or 2
            generated_ids = temp_pruner.generate(
                model_obj.model, past_key_values, hidden_states, position_ids,
                max_new_tokens=64, eos_token_id=eos_token_id,
            )
            answer = model_obj.processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

            acc = textvqa_accuracy(answer, answers)
            correct += acc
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


# Top configs from POPE diagnostic
CONFIGS = {
    "A_v4_current": {
        16: (0.88, 0.96),
        24: (0.65, 0.90),
    },
    "B_aggr_L24": {
        16: (0.85, 0.93),
        24: (0.45, 0.70),
    },
    "C_three_stage": {
        16: (0.88, 0.95),
        20: (0.70, 0.85),
        24: (0.45, 0.65),
    },
    "D_four_stage": {
        16: (0.90, 0.96),
        20: (0.75, 0.88),
        24: (0.55, 0.75),
        28: (0.38, 0.58),
    },
    "E_single_L24": {
        24: (0.40, 0.65),
    },
    "F_L20_L28": {
        20: (0.80, 0.92),
        28: (0.40, 0.60),
    },
    "G_late_three": {
        20: (0.85, 0.93),
        24: (0.65, 0.80),
        28: (0.42, 0.60),
    },
}


if __name__ == "__main__":
    print("=" * 70)
    print("TAPS-VLM Aggressive Config — TextVQA Diagnostic")
    print("=" * 70)

    print("\nLoading model...")
    model_obj = LLaVATAPSModel(model_path=MODEL_PATH, method="taps_vlm")

    print(f"\nLoading {MAX_SAMPLES} TextVQA samples...")
    samples = load_textvqa_samples(DATA_DIR, MAX_SAMPLES)
    print(f"Loaded {len(samples)} samples")

    # Baseline
    print("\n--- Baseline ---")
    correct = 0.0
    total = 0
    for item in tqdm(samples, desc="Baseline", ncols=80):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image):
                continue
            image = image.convert("RGB")
            prompt = item["question"]
            answers = item["answers"]
            answer = model_obj.generate_baseline(image, prompt, max_new_tokens=64)
            correct += textvqa_accuracy(answer, answers)
            total += 1
        except:
            continue
    baseline_acc = correct / max(total, 1) * 100
    print(f"  Baseline: Acc={baseline_acc:.1f}% | Tokens=576 | N={total}")

    # Test configs
    print("\n--- Pruning Configurations ---")
    results = {}
    for name, config in CONFIGS.items():
        schedule_fn = make_schedule_fn(config)
        acc, avg_tokens = evaluate_config(model_obj, samples, schedule_fn, name)
        results[name] = {"acc": acc, "tokens": avg_tokens, "retention": avg_tokens / 576 * 100}

    # Summary
    print("\n" + "=" * 70)
    print(f"{'Config':<25} | {'Acc':>6} | {'Tokens':>7} | {'Ret%':>5} | {'Δ Acc':>6}")
    print("-" * 70)
    print(f"{'Baseline':<25} | {baseline_acc:>5.1f}% | {'576':>7} | {'100':>4}% | {'+0.0':>6}")
    for name, r in sorted(results.items(), key=lambda x: -x[1]['acc']):
        delta = r['acc'] - baseline_acc
        print(f"{name:<25} | {r['acc']:>5.1f}% | {r['tokens']:>6.0f} | {r['retention']:>4.0f}% | {delta:>+5.1f}%")
    print("=" * 70)
