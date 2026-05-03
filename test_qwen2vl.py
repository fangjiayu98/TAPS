"""
Test script for Qwen2-VL + TAPS-VLM integration.

Tests:
1. Model loading
2. Baseline generation (no compression)
3. TAPS-VLM progressive compression generation
4. Two-pass compression (fallback method)

Usage:
    python test_qwen2vl.py

NOTE: Requires GPU with sufficient VRAM (~16GB for float16).
"""

import sys
import os
import time
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image
import requests
from io import BytesIO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


MODEL_PATH = "/root/autodl-tmp/models/qwen2-vl-7b"


def create_test_image(size=(224, 224)):
    """Create a simple synthetic test image with colored rectangles."""
    import numpy as np
    img_array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    # Red rectangle top-left
    img_array[10:80, 10:100, 0] = 255
    # Green rectangle center
    img_array[80:150, 60:160, 1] = 255
    # Blue rectangle bottom-right
    img_array[140:210, 120:210, 2] = 255
    # White text area
    img_array[50:70, 50:170, :] = 255
    return Image.fromarray(img_array)


def download_test_image():
    """Try to download a real test image; fall back to synthetic."""
    try:
        url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        logger.warning(f"Failed to download test image: {e}. Using synthetic image.")
        return create_test_image()


def test_model_loading():
    """Test 1: Load the Qwen2-VL model with TAPS-VLM adapter."""
    logger.info("=" * 60)
    logger.info("TEST 1: Model Loading")
    logger.info("=" * 60)

    from src.models.qwen2vl_taps_integration import Qwen2VLTAPSModel

    start = time.time()
    model = Qwen2VLTAPSModel(
        model_path=MODEL_PATH,
        device="cuda",
        dtype=torch.float16,
        method="taps_vlm",
        pruning_layers=[16, 24],
    )
    elapsed = time.time() - start

    logger.info(f"Model loaded in {elapsed:.1f}s")
    logger.info(f"  Hidden dim: {model.hidden_dim}")
    logger.info(f"  Num layers: {model.num_layers}")
    logger.info(f"  Image token ID: {model.image_token_id}")
    logger.info(f"  Pruning layers: {model.pruner.pruning_layers}")

    return model


def test_baseline_generation(model, image):
    """Test 2: Baseline generation without compression."""
    logger.info("=" * 60)
    logger.info("TEST 2: Baseline Generation (no compression)")
    logger.info("=" * 60)

    prompts = [
        "Describe this image briefly.",
        "What colors do you see in this image?",
        "Is there a cat in this image?",
    ]

    for prompt in prompts:
        logger.info(f"\nPrompt: {prompt}")
        start = time.time()
        answer = model.generate_baseline(image, prompt, max_new_tokens=64)
        elapsed = time.time() - start
        logger.info(f"Answer: {answer}")
        logger.info(f"Time: {elapsed:.2f}s")


def test_taps_compression(model, image):
    """Test 3: TAPS-VLM progressive compression generation."""
    logger.info("=" * 60)
    logger.info("TEST 3: TAPS-VLM Progressive Compression")
    logger.info("=" * 60)

    test_cases = [
        # (prompt, description) — varying complexity
        ("Is there a cat in this image?", "Binary question (low complexity)"),
        ("Describe what you see in this image.", "Scene description (medium complexity)"),
        ("How many distinct colored regions are in this image?", "Counting (high complexity)"),
        ("What text can you read in this image?", "OCR-like (high complexity)"),
    ]

    for prompt, desc in test_cases:
        logger.info(f"\n[{desc}]")
        logger.info(f"Prompt: {prompt}")
        start = time.time()
        result = model.generate_with_compression(
            image, prompt, max_new_tokens=64,
            method="taps_vlm", use_progressive=True,
        )
        elapsed = time.time() - start

        logger.info(f"Answer: {result['answer']}")
        logger.info(f"Complexity: {result.get('complexity', 'N/A'):.3f}")
        logger.info(f"Visual tokens: {result['kept_tokens']}/{result['total_tokens']} "
                     f"(compression: {result['compression_ratio']:.1%})")
        if "schedule" in result:
            logger.info(f"Schedule: {result['schedule']}")
        if "flops_stats" in result:
            fs = result["flops_stats"]
            logger.info(f"FLOPs reduction: {fs['flops_reduction']:.1%}")
        if "pruning_details" in result:
            for layer, detail in result["pruning_details"].items():
                logger.info(f"  Layer {layer}: {detail['before']} -> {detail['after']} "
                             f"(pruned {detail['pruned']})")
        logger.info(f"Time: {elapsed:.2f}s")


def test_evaluate_sample(model, image):
    """Test 4: evaluate_sample interface (with fallback)."""
    logger.info("=" * 60)
    logger.info("TEST 4: evaluate_sample interface")
    logger.info("=" * 60)

    prompt = "What is the main subject of this image?"

    # Test with TAPS-VLM
    logger.info(f"\nPrompt: {prompt}")
    result_taps = model.evaluate_sample(image, prompt, method="taps_vlm")
    logger.info(f"[TAPS-VLM] Answer: {result_taps['answer']}")
    logger.info(f"[TAPS-VLM] Method: {result_taps['method']}")

    # Test with no compression
    result_none = model.evaluate_sample(image, prompt, method="none")
    logger.info(f"[Baseline] Answer: {result_none['answer']}")
    logger.info(f"[Baseline] Method: {result_none['method']}")


def test_input_preparation(model, image):
    """Test 5: Input preparation and visual token detection."""
    logger.info("=" * 60)
    logger.info("TEST 5: Input Preparation & Visual Token Detection")
    logger.info("=" * 60)

    prompt = "Describe this image."
    inputs = model._prepare_inputs(image, prompt)

    logger.info(f"Input IDs shape: {inputs['input_ids'].shape}")
    logger.info(f"Attention mask shape: {inputs.get('attention_mask', 'N/A')}")
    if "pixel_values" in inputs:
        logger.info(f"Pixel values shape: {inputs['pixel_values'].shape}")
    if "image_grid_thw" in inputs:
        logger.info(f"Image grid THW: {inputs['image_grid_thw']}")

    v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])
    logger.info(f"Visual token range: [{v_start}, {v_end}) = {num_visual} tokens")

    # Test embeddings and 3D position IDs
    inputs_embeds, position_ids = model._get_inputs_embeds_and_position_ids(inputs)
    logger.info(f"Inputs embeds shape: {inputs_embeds.shape}")
    logger.info(f"Position IDs shape: {position_ids.shape} (expected [3, B, S])")


def main():
    logger.info("Qwen2-VL + TAPS-VLM Integration Tests")
    logger.info("=" * 60)

    # Check GPU
    if not torch.cuda.is_available():
        logger.error("CUDA not available! Qwen2-VL requires GPU.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # Check model exists
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model not found at {MODEL_PATH}")
        logger.error("Please download with: huggingface_hub.snapshot_download('Qwen/Qwen2-VL-7B-Instruct', ...)")
        sys.exit(1)

    # Get test image
    image = download_test_image()
    logger.info(f"Test image: {image.size}")

    # Run tests
    model = test_model_loading()

    test_input_preparation(model, image)
    test_baseline_generation(model, image)
    test_taps_compression(model, image)
    test_evaluate_sample(model, image)

    logger.info("\n" + "=" * 60)
    logger.info("All tests completed!")
    logger.info("=" * 60)

    # Memory summary
    if torch.cuda.is_available():
        mem_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mem_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        logger.info(f"Peak GPU memory allocated: {mem_allocated:.2f} GB")
        logger.info(f"Peak GPU memory reserved: {mem_reserved:.2f} GB")


if __name__ == "__main__":
    main()
