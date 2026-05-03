"""
Smoke test for Progressive KV-Cache Pruning Engine.

Verifies:
1. Model loads correctly with progressive pruner
2. Progressive prefill runs without errors
3. Generation produces valid text
4. FLOPs stats are computed
5. Latency is measured
6. Different complexity values produce different schedules
"""

import os
import sys
import time
import torch
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.llava_taps_integration import (
    LLaVATAPSModel,
    ProgressivePruner,
    complexity_to_schedule,
    keyword_predict_complexity,
    compute_importance_from_attention,
)


def test_complexity_to_schedule():
    """Test that complexity_to_schedule produces valid, monotonic schedules."""
    print("\n--- Test: complexity_to_schedule ---")

    for c in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sched = complexity_to_schedule(c, 576)
        print(f"  complexity={c:.2f} → schedule={sched}")

        # Check monotonically decreasing
        prev = 576
        for layer in sorted(sched.keys()):
            assert sched[layer] <= prev, f"Not monotonic: layer {layer} has {sched[layer]} > {prev}"
            assert sched[layer] >= 1, f"Schedule has 0 tokens at layer {layer}"
            prev = sched[layer]

    # Higher complexity should keep more tokens
    sched_low = complexity_to_schedule(0.0, 576)
    sched_high = complexity_to_schedule(1.0, 576)
    for layer in sched_low:
        assert sched_high[layer] >= sched_low[layer], \
            f"High complexity keeps fewer tokens at layer {layer}"

    print("  PASSED")


def test_keyword_complexity():
    """Test keyword-based complexity prediction."""
    print("\n--- Test: keyword_predict_complexity ---")

    fine_prompts = [
        "What text is written on the sign?",
        "How many people are in the image?",
        "What is the phone number shown?",
    ]
    coarse_prompts = [
        "Describe the overall scene.",
        "What is in the image?",
        "What do you see in this picture?",
    ]

    for p in fine_prompts:
        c = keyword_predict_complexity(p)
        print(f"  FINE: '{p}' → complexity={c:.3f}")
        assert c > 0.5, f"Fine-grained prompt should have complexity > 0.5, got {c}"

    for p in coarse_prompts:
        c = keyword_predict_complexity(p)
        print(f"  COARSE: '{p}' → complexity={c:.3f}")
        assert c < 0.55, f"Coarse prompt should have complexity < 0.55, got {c}"

    print("  PASSED")


def test_progressive_inference(model_path: str):
    """End-to-end test of progressive KV-cache pruning inference."""
    print("\n--- Test: Progressive Inference (End-to-End) ---")

    # Create a simple test image
    img = Image.new("RGB", (336, 336), color=(100, 150, 200))

    # Load model
    print("  Loading model...")
    model = LLaVATAPSModel(
        model_path,
        pruning_layers=[2, 8, 16],
    )
    print(f"  Model loaded. Hidden dim={model.hidden_dim}")

    # Test 1: Progressive TAPS-VLM
    print("\n  [Test 1] Progressive TAPS-VLM inference...")
    prompt = "What is in this image?"

    t0 = time.perf_counter()
    result = model.generate_with_compression(
        img, prompt, max_new_tokens=30, use_progressive=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    print(f"    Answer: '{result['answer']}'")
    print(f"    Kept tokens: {result['kept_tokens']}/{result['total_tokens']}")
    print(f"    Compression: {result['compression_ratio']:.1%}")
    print(f"    Complexity: {result.get('complexity', 'N/A')}")
    print(f"    Schedule: {result.get('schedule', 'N/A')}")
    print(f"    Method: {result['method']}")
    print(f"    Time: {(t1-t0)*1000:.0f}ms")

    if "flops_stats" in result:
        fs = result["flops_stats"]
        print(f"    FLOPs: baseline={fs['baseline_layer_tokens']}, "
              f"progressive={fs['progressive_layer_tokens']}, "
              f"reduction={fs['flops_reduction']:.1%}")

    if "pruning_details" in result:
        print(f"    Pruning details: {result['pruning_details']}")

    assert result["answer"], "Progressive inference produced empty answer"
    assert result["method"] == "taps_vlm_progressive"
    assert result["kept_tokens"] < result["total_tokens"], "No pruning occurred"
    assert result.get("flops_stats", {}).get("flops_reduction", 0) > 0, "No FLOPs reduction"
    print("    PASSED")

    # Test 2: Baseline (no compression)
    print("\n  [Test 2] Baseline inference...")
    t0 = time.perf_counter()
    baseline_answer = model.generate_baseline(img, prompt, max_new_tokens=30)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"    Answer: '{baseline_answer}'")
    print(f"    Time: {(t1-t0)*1000:.0f}ms")
    assert baseline_answer, "Baseline produced empty answer"
    print("    PASSED")

    # Test 3: Fine-grained prompt (should keep more tokens)
    print("\n  [Test 3] Fine-grained prompt (higher complexity)...")
    fine_prompt = "What text is written on the sign in this image?"
    result_fine = model.generate_with_compression(
        img, fine_prompt, max_new_tokens=30, use_progressive=True,
    )
    print(f"    Complexity: {result_fine.get('complexity', 'N/A')}")
    print(f"    Kept tokens: {result_fine['kept_tokens']}")
    print(f"    Schedule: {result_fine.get('schedule', 'N/A')}")

    # Fine-grained should have higher complexity and keep more tokens
    c_coarse = result.get("complexity", 0.5)
    c_fine = result_fine.get("complexity", 0.5)
    print(f"    Coarse complexity: {c_coarse:.3f}, Fine complexity: {c_fine:.3f}")
    assert c_fine >= c_coarse, \
        f"Fine-grained prompt should have higher complexity ({c_fine} < {c_coarse})"
    print("    PASSED")

    # Test 4: Two-pass fallback (for baseline methods)
    print("\n  [Test 4] Two-pass FastV-style inference...")
    result_fastv = model.generate_with_compression(
        img, prompt, max_new_tokens=30, method="fastv", use_progressive=False,
    )
    print(f"    Answer: '{result_fastv['answer']}'")
    print(f"    Kept tokens: {result_fastv['kept_tokens']}")
    print(f"    Method: {result_fastv['method']}")
    assert result_fastv["answer"], "FastV two-pass produced empty answer"
    print("    PASSED")

    # Test 5: Latency comparison
    print("\n  [Test 5] Latency comparison (3 runs each)...")

    # Warmup
    for _ in range(2):
        model.generate_baseline(img, prompt, max_new_tokens=10)
        model.generate_with_compression(img, prompt, max_new_tokens=10, use_progressive=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    baseline_times = []
    progressive_times = []

    for _ in range(3):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate_baseline(img, prompt, max_new_tokens=10)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        baseline_times.append((time.perf_counter() - t0) * 1000)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate_with_compression(img, prompt, max_new_tokens=10, use_progressive=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        progressive_times.append((time.perf_counter() - t0) * 1000)

    avg_base = np.mean(baseline_times)
    avg_prog = np.mean(progressive_times)
    speedup = avg_base / avg_prog if avg_prog > 0 else 0

    print(f"    Baseline:    {avg_base:.0f}ms (avg over 3 runs)")
    print(f"    Progressive: {avg_prog:.0f}ms (avg over 3 runs)")
    print(f"    Speedup: {speedup:.2f}x")
    print("    PASSED (latency measured)")

    del model
    torch.cuda.empty_cache()

    print("\n=== ALL PROGRESSIVE INFERENCE TESTS PASSED ===")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
                        default="models/llava-hf/llava-1.5-7b-hf",
                        help="Path to LLaVA model")
    args = parser.parse_args()

    # Unit tests (no GPU needed)
    test_complexity_to_schedule()
    test_keyword_complexity()

    # Integration tests (need GPU + model)
    if torch.cuda.is_available():
        test_progressive_inference(args.model_path)
    else:
        print("\nSkipping integration tests (no CUDA available)")

    print("\nDone.")
