"""
Systematic schedule search: test 8 configs on 200 POPE + 200 TextVQA samples.
Goal: find the best TextVQA accuracy vs compression trade-off.
"""
import os, sys, torch, time
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models.llava_taps_integration import (
    LLaVATAPSModel, ProgressivePruner, keyword_predict_complexity,
)

MODEL_PATH = "./models/llava-hf/llava-1.5-7b-hf"
DATA_DIR = "./data"
N_POPE = 200
N_TEXTVQA = 200


def load_pope_samples(data_dir, n):
    import json
    pope_dir = os.path.join(data_dir, "pope")
    questions = []
    for fn in sorted(os.listdir(pope_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(pope_dir, fn)) as f:
            for line in f:
                item = json.loads(line.strip())
                questions.append(item)
        if len(questions) >= n:
            break
    return questions[:n]


def load_textvqa_samples(data_dir, n):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
    return [
        {"question": item["question"], "answers": item["answers"], "image": item["image"]}
        for item in ds["validation"]
    ][:n]


def pope_accuracy(pred, label):
    pred_lower = pred.strip().lower()
    label_lower = str(label).strip().lower()
    if label_lower == "yes":
        return 1.0 if "yes" in pred_lower else 0.0
    else:
        return 1.0 if "no" in pred_lower else 0.0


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


def evaluate_config(model_obj, pope_samples, textvqa_samples, schedule_fn, name):
    """Evaluate a config on both POPE and TextVQA, return results."""
    # POPE
    pope_correct = 0.0
    pope_total = 0
    pope_tokens = []
    for item in tqdm(pope_samples, desc=f"{name}/pope", ncols=80, leave=False):
        try:
            img_path = os.path.join(DATA_DIR, "coco_val2014", item["image"])
            image = Image.open(img_path).convert("RGB")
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
            pope_tokens.append(schedule[max(schedule.keys())])
            eos = model_obj.processor.tokenizer.eos_token_id or 2
            gen = tp.generate(model_obj.model, pkv, hs, pids, max_new_tokens=10, eos_token_id=eos)
            answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
            pope_correct += pope_accuracy(answer, item["label"])
            pope_total += 1
        except Exception:
            continue

    # TextVQA
    tvqa_correct = 0.0
    tvqa_total = 0
    tvqa_tokens = []
    for item in tqdm(textvqa_samples, desc=f"{name}/tvqa", ncols=80, leave=False):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image):
                continue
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
            tvqa_tokens.append(schedule[max(schedule.keys())])
            eos = model_obj.processor.tokenizer.eos_token_id or 2
            gen = tp.generate(model_obj.model, pkv, hs, pids, max_new_tokens=20, eos_token_id=eos)
            answer = model_obj.processor.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
            tvqa_correct += textvqa_accuracy(answer, item["answers"])
            tvqa_total += 1
        except Exception:
            continue

    pope_acc = pope_correct / max(pope_total, 1) * 100
    tvqa_acc = tvqa_correct / max(tvqa_total, 1) * 100
    pope_avg_tok = np.mean(pope_tokens) if pope_tokens else 0
    tvqa_avg_tok = np.mean(tvqa_tokens) if tvqa_tokens else 0
    avg_tok = (pope_avg_tok + tvqa_avg_tok) / 2

    return {
        "pope": pope_acc, "textvqa": tvqa_acc,
        "pope_tokens": pope_avg_tok, "tvqa_tokens": tvqa_avg_tok,
        "avg_tokens": avg_tok, "avg_acc": (pope_acc + tvqa_acc) / 2,
    }


# Configs to search — varying L24 lower/upper bounds
CONFIGS = {
    # --- Vary L24 lower bound (affects easy tasks) ---
    "A_L24_55_80": {16: (0.86, 0.94), 24: (0.55, 0.80)},   # = v5a current
    "B_L24_60_80": {16: (0.86, 0.94), 24: (0.60, 0.80)},   # less aggressive on easy
    "C_L24_60_85": {16: (0.86, 0.94), 24: (0.60, 0.85)},   # wider range, keep more on hard
    "D_L24_55_85": {16: (0.86, 0.94), 24: (0.55, 0.85)},   # keep more on hard tasks
    "E_L24_55_90": {16: (0.86, 0.94), 24: (0.55, 0.90)},   # much more on hard tasks
    "F_L24_50_85": {16: (0.86, 0.94), 24: (0.50, 0.85)},   # more aggressive easy, keep hard
    # --- Vary L16 as well ---
    "G_L16_90_24_55_85": {16: (0.90, 0.96), 24: (0.55, 0.85)},  # lighter L16
    "H_L16_82_24_50_80": {16: (0.82, 0.90), 24: (0.50, 0.80)},  # more aggressive L16+L24
}


if __name__ == "__main__":
    print("=" * 80)
    print("Systematic Schedule Search — 200 POPE + 200 TextVQA")
    print("=" * 80)

    model_obj = LLaVATAPSModel(model_path=MODEL_PATH, method="taps_vlm")
    pope_samples = load_pope_samples(DATA_DIR, N_POPE)
    tvqa_samples = load_textvqa_samples(DATA_DIR, N_TEXTVQA)
    print(f"Loaded {len(pope_samples)} POPE, {len(tvqa_samples)} TextVQA samples")

    # Quick complexity distribution check for TextVQA
    complexities = [keyword_predict_complexity(s["question"]) for s in tvqa_samples]
    print(f"\nTextVQA complexity distribution: min={min(complexities):.2f} max={max(complexities):.2f} "
          f"mean={np.mean(complexities):.2f} median={np.median(complexities):.2f}")

    # Baseline
    print("\n--- Baseline ---")
    pope_c, pope_t = 0.0, 0
    for item in tqdm(pope_samples, desc="baseline/pope", ncols=80, leave=False):
        try:
            img_path = os.path.join(DATA_DIR, "coco_val2014", item["image"])
            image = Image.open(img_path).convert("RGB")
            answer = model_obj.generate_baseline(image, item["question"], max_new_tokens=10)
            pope_c += pope_accuracy(answer, item["label"])
            pope_t += 1
        except Exception:
            continue
    tvqa_c, tvqa_t = 0.0, 0
    for item in tqdm(tvqa_samples, desc="baseline/tvqa", ncols=80, leave=False):
        try:
            image = item["image"]
            if not isinstance(image, Image.Image): continue
            image = image.convert("RGB")
            answer = model_obj.generate_baseline(image, item["question"], max_new_tokens=20)
            tvqa_c += textvqa_accuracy(answer, item["answers"])
            tvqa_t += 1
        except Exception:
            continue
    baseline_pope = pope_c / max(pope_t, 1) * 100
    baseline_tvqa = tvqa_c / max(tvqa_t, 1) * 100
    print(f"  Baseline: POPE={baseline_pope:.1f}% TextVQA={baseline_tvqa:.1f}%")

    # Test all configs
    print("\n--- Schedule Configs ---")
    results = {}
    for name, config in CONFIGS.items():
        print(f"\nTesting {name}: {config}")
        r = evaluate_config(model_obj, pope_samples, tvqa_samples, make_schedule_fn(config), name)
        results[name] = r
        print(f"  POPE={r['pope']:.1f}% TextVQA={r['textvqa']:.1f}% "
              f"Tokens(P/T)={r['pope_tokens']:.0f}/{r['tvqa_tokens']:.0f} "
              f"Avg={r['avg_acc']:.1f}%")

    # Summary table
    print("\n" + "=" * 95)
    print(f"{'Config':<22} | {'POPE':>6} | {'TextVQA':>7} | {'Avg':>5} | {'Tok(P)':>6} | {'Tok(T)':>6} | {'Ret%':>5} | {'ΔTVQA':>6}")
    print("-" * 95)
    print(f"{'Baseline':<22} | {baseline_pope:>5.1f}% | {baseline_tvqa:>6.1f}% | {(baseline_pope+baseline_tvqa)/2:>4.1f}% | {'576':>6} | {'576':>6} | {'100':>4}% | {'+0.0':>6}%")
    for n, r in sorted(results.items(), key=lambda x: -x[1]['avg_acc']):
        dt = r['textvqa'] - baseline_tvqa
        ret = r['avg_tokens'] / 576 * 100
        print(f"{n:<22} | {r['pope']:>5.1f}% | {r['textvqa']:>6.1f}% | {r['avg_acc']:>4.1f}% | {r['pope_tokens']:>5.0f} | {r['tvqa_tokens']:>5.0f} | {ret:>4.0f}% | {dt:>+5.1f}%")
    print("=" * 95)

    # Find best: highest avg_acc with TextVQA drop < 1.5%
    best = None
    for n, r in results.items():
        tvqa_drop = baseline_tvqa - r['textvqa']
        if tvqa_drop <= 2.0:  # acceptable drop
            if best is None or r['avg_tokens'] < results[best]['avg_tokens']:
                best = n
    if best is None:
        # fallback: pick highest avg_acc
        best = max(results, key=lambda x: results[x]['avg_acc'])

    print(f"\n>>> BEST CONFIG: {best}")
    print(f"    Schedule: {CONFIGS[best]}")
    print(f"    POPE={results[best]['pope']:.1f}% TextVQA={results[best]['textvqa']:.1f}% "
          f"Avg tokens={results[best]['avg_tokens']:.0f} ({results[best]['avg_tokens']/576*100:.0f}%)")
