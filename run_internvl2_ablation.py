#!/usr/bin/env python3
"""
InternVL2-8B Layer Ablation: Prove layer maturity generalizes beyond LLaVA.

Core experiment:
  For each pruning layer L in [2, 4, 8, 12, 16, 20, 24, 28]:
    1. Forward pass through LLM to get hidden states at layer L
    2. Compute visual token importance from hidden states (similarity-based)
    3. Select top-K visual tokens
    4. Create pruned input embeddings (remove unselected visual tokens)
    5. Generate with pruned embeddings
    6. Measure accuracy

This tests whether the "layer maturity" finding transfers to InternVL2-8B
(InternLM2 backbone, different from LLaVA's LLaMA backbone).

Uses hidden-state-based importance (not attention) to avoid flash_attn limitations.
"""

import os, sys, json, time, torch, gc
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset

INTERNVL2_PATH = "/root/autodl-tmp/models/internvl2-8b/OpenGVLab/InternVL2-8B"


def _reinit_rope(model):
    """Reinitialize rotary embeddings after loading from meta device.

    Non-persistent buffers (inv_freq, cos_cached, sin_cached) are not saved in
    the state dict. When models are created on meta device (transformers 5.0),
    these become uninitialized garbage after .to(device). This recomputes them.
    """
    for layer in model.language_model.model.layers:
        attn = layer.attention
        config = model.language_model.config
        dim = attn.head_dim
        base = config.rope_theta
        max_pos = config.max_position_embeddings
        device = attn.rotary_emb.inv_freq.device

        # Recompute inv_freq
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
        attn.rotary_emb.inv_freq = inv_freq

        # Recompute cos/sin cache
        attn.rotary_emb._set_cos_sin_cache(
            seq_len=max_pos, device=device, dtype=torch.get_default_dtype()
        )


def load_internvl2_model(model_path: str, device: str = "cuda"):
    """Load InternVL2-8B with eager attention for hidden state extraction."""
    from transformers import AutoModel, AutoTokenizer
    from transformers.modeling_utils import PreTrainedModel

    # Monkey-patch to prevent transformers 5.0 from re-initializing loaded weights.
    # _initialize_missing_keys calls initialize_weights() which can corrupt weights
    # loaded from safetensors for remote code models that use .data.normal_() in _init_weights.
    _orig_init_missing = PreTrainedModel._initialize_missing_keys
    PreTrainedModel._initialize_missing_keys = lambda self, *a, **kw: None

    print("Loading InternVL2-8B...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Load with bf16 and eager attention (needed for output_attentions)
    model = AutoModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        use_flash_attn=False,  # Disable flash attention for attention output
    ).to(device).eval()

    # Restore original method
    PreTrainedModel._initialize_missing_keys = _orig_init_missing

    # Reinitialize rotary embeddings (non-persistent buffers lost during meta init)
    _reinit_rope(model)

    print(f"  Model loaded. LLM layers: {len(model.language_model.model.layers)}")
    print(f"  Visual tokens per tile: {model.num_image_token}")
    return model, tokenizer


def prepare_input(model, tokenizer, image: Image.Image, question: str, device: str = "cuda"):
    """Prepare InternVL2 input: pixel_values, input_ids, attention_mask, image token positions."""
    from torchvision import transforms

    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'

    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_context_token_id = img_context_token_id

    # Build conversation
    from importlib import import_module
    conv_module = import_module(f"{model.__class__.__module__.rsplit('.', 1)[0]}.conversation")
    get_conv_template = conv_module.get_conv_template

    if '<image>' not in question:
        question = '<image>\n' + question

    template = get_conv_template(model.template)
    template.system_message = model.system_message
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

    # Process image - single tile for simplicity
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pixel_values = transform(image).unsqueeze(0).to(device, dtype=torch.bfloat16)  # [1, 3, 448, 448]

    # Replace <image> with actual image tokens
    num_patches = 1  # Single tile
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * model.num_image_token * num_patches + IMG_END_TOKEN
    query = query.replace('<image>', image_tokens, 1)

    model_inputs = tokenizer(query, return_tensors='pt')
    input_ids = model_inputs['input_ids'].to(device)
    attention_mask = model_inputs['attention_mask'].to(device)

    # Find image token positions
    img_positions = (input_ids[0] == img_context_token_id).nonzero(as_tuple=True)[0]
    if len(img_positions) > 0:
        v_start = img_positions[0].item()
        v_end = img_positions[-1].item() + 1
        num_visual = v_end - v_start
    else:
        v_start, v_end, num_visual = 0, 0, 0

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "eos_token_id": eos_token_id,
        "v_start": v_start,
        "v_end": v_end,
        "num_visual": num_visual,
        "num_patches": num_patches,
    }


@torch.no_grad()
def get_importance_at_layer(model, inputs: dict, target_layer: int) -> torch.Tensor:
    """Get visual token importance based on hidden states at target_layer.

    Uses two signals:
    1. Cross-modal similarity: cosine similarity between visual and text hidden states
    2. Hidden state L2 norm: information density
    """
    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    attention_mask = inputs["attention_mask"]
    v_start = inputs["v_start"]
    v_end = inputs["v_end"]
    num_visual = inputs["num_visual"]

    if num_visual == 0:
        return torch.ones(1, device=input_ids.device)

    # Extract visual features
    vit_embeds = model.extract_feature(pixel_values)  # [1, num_visual, hidden_dim]

    # Build input embeddings (same as model.forward)
    input_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    B, N, C = input_embeds.shape
    input_embeds = input_embeds.reshape(B * N, C)
    flat_ids = input_ids.reshape(B * N)
    selected = (flat_ids == model.img_context_token_id)
    vit_flat = vit_embeds.reshape(-1, C)
    n_token = selected.sum()
    input_embeds[selected] = input_embeds[selected] * 0.0 + vit_flat[:n_token]
    input_embeds = input_embeds.reshape(B, N, C)

    # Forward through LLM layers up to target_layer to get hidden states
    lm = model.language_model.model  # InternLM2Model
    hidden_states = input_embeds

    # Apply embed_layernorm if exists
    if hasattr(lm, 'tok_embeddings'):
        pass  # InternLM2 uses tok_embeddings as embedding, already done above

    # Forward through layers
    position_ids = torch.arange(N, device=input_ids.device).unsqueeze(0)

    for layer_idx in range(min(target_layer + 1, len(lm.layers))):
        layer = lm.layers[layer_idx]
        layer_out = layer(
            hidden_states,
            attention_mask=None,  # Causal mask is built internally
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
        )
        hidden_states = layer_out[0]

    # Compute importance from hidden states at target layer
    visual_hs = hidden_states[:, v_start:v_end, :]  # [B, V, d]
    text_hs = hidden_states[:, v_end:, :]  # [B, T, d]

    if text_hs.shape[1] > 0:
        # Cross-modal importance: similarity to mean text representation
        text_mean = text_hs.mean(dim=1, keepdim=True)  # [B, 1, d]
        text_mean = text_mean / (text_mean.norm(dim=-1, keepdim=True) + 1e-8)
        visual_norm = visual_hs / (visual_hs.norm(dim=-1, keepdim=True) + 1e-8)
        cross_imp = (visual_norm * text_mean).sum(dim=-1)  # [B, V] cosine similarity
    else:
        cross_imp = torch.zeros(1, num_visual, device=hidden_states.device)

    # L2 norm importance
    norm_imp = visual_hs.norm(dim=-1)  # [B, V]
    norm_min = norm_imp.min(dim=-1, keepdim=True).values
    norm_max = norm_imp.max(dim=-1, keepdim=True).values
    norm_imp = (norm_imp - norm_min) / (norm_max - norm_min + 1e-8)

    # Cross-modal normalize
    cross_min = cross_imp.min(dim=-1, keepdim=True).values
    cross_max = cross_imp.max(dim=-1, keepdim=True).values
    cross_imp = (cross_imp - cross_min) / (cross_max - cross_min + 1e-8)

    # Combined importance (70% cross-modal, 30% norm)
    importance = 0.7 * cross_imp + 0.3 * norm_imp

    return importance  # [B, V]


@torch.no_grad()
def generate_with_pruning(
    model, tokenizer, inputs: dict,
    importance: torch.Tensor,
    keep_ratio: float,
    max_new_tokens: int = 5,
) -> str:
    """Generate with pruned visual tokens based on pre-computed importance."""
    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    v_start = inputs["v_start"]
    v_end = inputs["v_end"]
    num_visual = inputs["num_visual"]
    eos_token_id = inputs["eos_token_id"]

    if num_visual == 0:
        # No visual tokens, just generate normally
        output = model.language_model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        return tokenizer.decode(output[0], skip_special_tokens=True)

    # Select top-K visual tokens
    keep_count = max(1, int(num_visual * keep_ratio))
    _, top_indices = importance[0].topk(keep_count)
    top_indices, _ = top_indices.sort()

    # Extract visual features
    vit_embeds = model.extract_feature(pixel_values)  # [1, num_visual, d]

    # Build full input embeddings
    input_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    B, N, C = input_embeds.shape
    input_embeds_flat = input_embeds.reshape(B * N, C)
    flat_ids = input_ids.reshape(B * N)
    selected = (flat_ids == model.img_context_token_id)
    vit_flat = vit_embeds.reshape(-1, C)
    n_token = selected.sum()
    input_embeds_flat[selected] = input_embeds_flat[selected] * 0.0 + vit_flat[:n_token]
    input_embeds = input_embeds_flat.reshape(B, N, C)

    # Prune: keep only selected visual tokens
    pre = input_embeds[:, :v_start, :]
    visual = input_embeds[:, v_start:v_end, :]
    post = input_embeds[:, v_end:, :]

    kept_visual = visual[:, top_indices, :]
    pruned_embeds = torch.cat([pre, kept_visual, post], dim=1)

    # Update attention mask
    new_len = pruned_embeds.shape[1]
    new_attn_mask = torch.ones(1, new_len, device=pruned_embeds.device, dtype=torch.long)

    # Generate
    output = model.language_model.generate(
        inputs_embeds=pruned_embeds,
        attention_mask=new_attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_token_id,
    )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    # Clean up response (remove conversation template artifacts)
    if '<|im_end|>' in response:
        response = response.split('<|im_end|>')[0]
    return response.strip()


@torch.no_grad()
def generate_baseline(model, tokenizer, inputs: dict, max_new_tokens: int = 5) -> str:
    """Generate without any pruning (baseline)."""
    response = model.chat(
        tokenizer,
        inputs["pixel_values"],
        inputs["raw_question"],
        generation_config={"max_new_tokens": max_new_tokens, "do_sample": False},
        num_patches_list=[inputs["num_patches"]],
    )
    return response


def check_answer(pred: str, gt: str, benchmark: str) -> bool:
    pred = pred.strip().lower()
    gt = str(gt).strip().lower()
    if benchmark == "pope":
        # Handle both direct ("Yes"/"No") and verbose ("There is no X") responses
        first_sent = pred.split('.')[0].split('\n')[0]
        if first_sent.startswith('yes') or first_sent.startswith('no'):
            return first_sent.startswith(gt)
        # Verbose response: check for negation cues
        has_neg = any(w in first_sent for w in ['no ', 'not ', "n't ", 'no,', 'no.', 'without'])
        if gt == 'yes':
            return not has_neg and len(first_sent) > 0
        else:  # gt == 'no'
            return has_neg
    elif benchmark == "textvqa":
        return gt in pred
    return False


# ============================================================================
# Main experiment
# ============================================================================

def run_ablation(
    model, tokenizer,
    samples: List[Dict],
    benchmark: str,
    pruning_layers: List[int],
    keep_ratio: float = 0.50,
    max_new_tokens: int = 5,
):
    """Run layer ablation on InternVL2."""
    results = {}

    # Baseline (no pruning)
    print("\n--- Baseline (no pruning) ---")
    correct = 0
    total = 0
    for s in tqdm(samples, desc="baseline"):
        try:
            inputs = prepare_input(model, tokenizer, s["image"], s["question"])
            inputs["raw_question"] = s["question"]
            response = generate_baseline(model, tokenizer, inputs, max_new_tokens)
            if check_answer(response, s["answer"], benchmark):
                correct += 1
            total += 1
        except Exception as e:
            print(f"Error: {e}")
            total += 1
    baseline_acc = correct / max(1, total) * 100
    results["baseline"] = {"accuracy": baseline_acc, "tokens": model.num_image_token, "correct": correct, "total": total}
    print(f"  Baseline: {baseline_acc:.1f}% ({correct}/{total})")

    # Layer ablation
    for layer in pruning_layers:
        print(f"\n--- Pruning at layer {layer} (keep {keep_ratio:.0%}) ---")
        correct = 0
        total = 0
        for s in tqdm(samples, desc=f"layer_{layer}"):
            try:
                inputs = prepare_input(model, tokenizer, s["image"], s["question"])

                importance = get_importance_at_layer(model, inputs, target_layer=layer)

                response = generate_with_pruning(
                    model, tokenizer, inputs,
                    importance, keep_ratio,
                    max_new_tokens=max_new_tokens,
                )
                if check_answer(response, s["answer"], benchmark):
                    correct += 1
                total += 1
            except Exception as e:
                print(f"Error: {e}")
                total += 1

        acc = correct / max(1, total) * 100
        kept = int(model.num_image_token * keep_ratio)
        results[f"layer_{layer}"] = {"accuracy": acc, "tokens": kept, "layer": layer, "correct": correct, "total": total}
        print(f"  Layer {layer}: {acc:.1f}% ({correct}/{total}), {kept} tokens")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--keep_ratio", type=float, default=0.50)
    parser.add_argument("--benchmarks", nargs="+", default=["pope"])
    parser.add_argument("--layers", nargs="+", type=int, default=[2, 4, 8, 12, 16, 20, 24, 28])
    parser.add_argument("--output_dir", default="experiments/internvl2")
    args = parser.parse_args()

    model, tokenizer = load_internvl2_model(INTERNVL2_PATH)
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    for bench in args.benchmarks:
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {bench}")
        print(f"{'='*60}")

        # Load data
        if bench == "pope":
            ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="./data/pope")
            samples = []
            for item in ds:
                if len(samples) >= args.max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                samples.append({"image": img, "question": item["question"], "answer": item["answer"]})
        elif bench == "textvqa":
            ds = load_dataset("lmms-lab/textvqa", split="validation", cache_dir="./data/textvqa")
            samples = []
            for item in ds:
                if len(samples) >= args.max_samples:
                    break
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                answers = item.get("answers", item.get("answer", ""))
                if isinstance(answers, list) and answers:
                    answer = answers[0]
                else:
                    answer = str(answers)
                samples.append({"image": img, "question": item["question"], "answer": answer})

        print(f"Loaded {len(samples)} samples")

        results = run_ablation(
            model, tokenizer, samples, bench,
            pruning_layers=args.layers,
            keep_ratio=args.keep_ratio,
            max_new_tokens=5 if bench == "pope" else 32,
        )
        all_results[bench] = results

    # Save
    out_path = os.path.join(args.output_dir, "internvl2_layer_ablation.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("InternVL2-8B LAYER ABLATION SUMMARY")
    print("=" * 60)
    for bench, results in all_results.items():
        print(f"\n{bench}:")
        print(f"  {'Config':<20} {'Acc':>8} {'Tokens':>8}")
        print(f"  {'-'*40}")
        for key, data in sorted(results.items(), key=lambda x: x[1].get("layer", -1)):
            label = key if key == "baseline" else f"layer {data.get('layer', '?')}"
            print(f"  {label:<20} {data['accuracy']:>7.1f}% {data['tokens']:>8}")
