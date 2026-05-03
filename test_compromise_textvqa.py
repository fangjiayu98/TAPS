"""
Test compromise schedules between v4 (conservative) and v5 (aggressive) on 100 TextVQA.
Goal: find the sweet spot between accuracy and compression.
"""
import os, sys, torch
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner,
)

MODEL_PATH = "/root/autodl-tmp/0205llm/TAPS-VLM/models/llava-hf/llava-1.5-7b-hf"
DATA_DIR = "/root/autodl-tmp/0205llm/TAPS-VLM/data"


def load_textvqa_samples(data_dir, max_samples=100):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
    return [
        {"question": item["question"], "answers": item["answers"], "image": item["image"]}
        for item in ds["validation"]
    ][:max_samples]


def textvqa_accuracy(pred, answers):
    pred_clean = pred.strip().lower()
    answer_list = [str(a).strip().lower() for a in answers] if isinstance(answers, list) else [str(answers).strip().lower()]
    return 1.0 if any(a in pred_clean or pred_clean in a for a in answer_list) else 0.0


def make_schedule_fn(config):
    def fn(complexity, num_visual=576):
        schedule = {}
        for layer, (low, high) in config.items():
            schedule[layer] = max(1, min(int(num_visual * (low + (high - low) * complexity)), num_visual))
        prev = num_visual
        for layer in sorted(schedule.keys()):
            schedule[layer] = min(schedule[layer], prev)
            prev = schedule[layer]
        return schedule
    return fn


def evaluate_config(model_obj, samples, schedule_fn, name):
    correct = 0.0
    total = 0
    token_counts = []
    for item in tqdm(samples, desc=name, ncols=80):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image): continue
            image = image.convert("RGB")
            inputs = model_obj._prepare_inputs(image, item["question"])
            v_start, v_end, nv = model_obj._find_visual_range(inputs["input_ids"])
            inputs_embeds, vit_imp = model_obj._get_inputs_embeds(inputs, return_vit_importance=True)
            complexity = model_obj.pruner.predict_complexity(item["question"], None)
            schedule = schedule_fn(complexity, nv)
            attn_mask = torch.ones(inputs_embeds.shape[0], inputs_embeds.shape[1], device=model_obj.device, dtype=torch.long)
            tp = ProgressivePruner(
                pruning_layers=sorted(schedule.keys()),
                tcp_module=model_obj.pruner.tcp_module,
                importance_momentum=model_obj.pruner.importance_momentum,
                importance_sample_layers=model_obj.pruner.importance_sample_layers,
            )
            pkv, hs, pids, stats = tp.prefill(model_obj.model, inputs_embeds, v_start, v_end, schedule, attn_mask, vit_importance=vit_imp)
            token_counts.append(schedule[max(schedule.keys())])
            eos = model_obj.processor.tokenizer.eos_token_id or 2
            gen = tp.generate(model_obj.model, pkv, hs, pids, max_new_tokens=64, eos_token_id=eos)
            answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
            correct += textvqa_accuracy(answer, item["answers"])
            total += 1
        except:
            continue
    acc = correct / max(total, 1) * 100
    avg_tok = np.mean(token_counts) if token_counts else 0
    print(f"  {name}: Acc={acc:.1f}% | Tokens={avg_tok:.0f} | Ret={avg_tok/576*100:.0f}% | N={total}")
    return acc, avg_tok


CONFIGS = {
    # v4 reference
    "v4_conservative": {16: (0.88, 0.96), 24: (0.65, 0.90)},
    # v5 reference
    "v5_aggressive": {16: (0.85, 0.93), 24: (0.45, 0.70)},
    # Compromise A: moderate L24
    "v5a_moderate": {16: (0.86, 0.94), 24: (0.55, 0.80)},
    # Compromise B: slightly more aggressive
    "v5b_balanced": {16: (0.85, 0.93), 24: (0.50, 0.75)},
    # Three-stage gentle
    "v5c_3stage": {16: (0.88, 0.95), 20: (0.78, 0.90), 24: (0.50, 0.72)},
}


if __name__ == "__main__":
    print("=" * 70)
    print("Compromise Schedule Diagnostic — TextVQA 100 samples")
    print("=" * 70)

    model_obj = LLaVATAPSModel(model_path=MODEL_PATH, method="taps_vlm")
    samples = load_textvqa_samples(DATA_DIR, 100)
    print(f"Loaded {len(samples)} TextVQA samples")

    # Baseline
    print("\n--- Baseline ---")
    correct = 0.0
    total = 0
    for item in tqdm(samples, desc="Baseline", ncols=80):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image): continue
            image = image.convert("RGB")
            answer = model_obj.generate_baseline(image, item["question"], max_new_tokens=64)
            correct += textvqa_accuracy(answer, item["answers"])
            total += 1
        except:
            continue
    baseline_acc = correct / max(total, 1) * 100
    print(f"  Baseline: Acc={baseline_acc:.1f}% | Tokens=576 | N={total}")

    print("\n--- Configs ---")
    results = {}
    for name, config in CONFIGS.items():
        acc, tok = evaluate_config(model_obj, samples, make_schedule_fn(config), name)
        results[name] = {"acc": acc, "tokens": tok}

    print("\n" + "=" * 70)
    print(f"{'Config':<22} | {'Acc':>6} | {'Tok':>5} | {'Ret%':>5} | {'Δ':>6}")
    print("-" * 70)
    print(f"{'Baseline':<22} | {baseline_acc:>5.1f}% | {'576':>5} | {'100':>4}% | {'+0.0':>6}")
    for n, r in sorted(results.items(), key=lambda x: -x[1]['acc']):
        d = r['acc'] - baseline_acc
        print(f"{n:<22} | {r['acc']:>5.1f}% | {r['tokens']:>4.0f} | {r['tokens']/576*100:>4.0f}% | {d:>+5.1f}%")
    print("=" * 70)
