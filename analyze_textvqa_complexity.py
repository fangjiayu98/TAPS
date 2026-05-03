#!/usr/bin/env python3
"""
Analyze TAPS-VLM complexity prediction and adaptive budget allocation on TextVQA.

Hypothesis: The 6% accuracy drop on TextVQA (53.6% vs 59.6% baseline) is caused by
the complexity prediction and adaptive budget allocation not giving TextVQA enough tokens.

This script:
1. Loads 100 TextVQA validation samples
2. Runs predict_complexity() on each question
3. Runs compute_adaptive_budget() to get keep/merge/prune counts
4. Prints detailed statistics and examples
"""

import sys
import os
import importlib.util

# Add project root and src to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src"))

import statistics
from collections import Counter

# Load the module directly to avoid __init__.py chain imports
_spec = importlib.util.spec_from_file_location(
    "llava_taps_integration",
    os.path.join(project_root, "src", "models", "llava_taps_integration.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
VisualTokenCompressor = _mod.VisualTokenCompressor


def main():
    print("=" * 80)
    print("TAPS-VLM TextVQA Complexity & Budget Analysis")
    print("=" * 80)
    print()

    # ---------------------------------------------------------------
    # 1. Load 100 TextVQA validation samples
    # ---------------------------------------------------------------
    print("[1/5] Loading TextVQA validation set (100 samples)...")
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/textvqa", cache_dir="./data/textvqa", split="validation")
    samples = [ds[i] for i in range(min(100, len(ds)))]
    print(f"  Loaded {len(samples)} samples from TextVQA validation set")
    print(f"  Dataset columns: {list(ds.column_names)}")
    print()

    # ---------------------------------------------------------------
    # 2 & 3. Run predict_complexity and compute_adaptive_budget
    # ---------------------------------------------------------------
    print("[2/5] Running complexity prediction and budget computation...")
    NUM_VISUAL = 576

    results = []
    for i, sample in enumerate(samples):
        question = sample["question"]

        # Innovation 1: TCP complexity prediction
        complexity = VisualTokenCompressor.predict_complexity(question)

        # Adaptive budget allocation
        keep_count, merge_count, prune_count = VisualTokenCompressor.compute_adaptive_budget(
            complexity, NUM_VISUAL
        )

        total_kept = keep_count + merge_count  # tokens that survive (kept + merged)
        compression_ratio = 1.0 - total_kept / NUM_VISUAL

        results.append({
            "idx": i,
            "question": question,
            "complexity": complexity,
            "keep_count": keep_count,
            "merge_count": merge_count,
            "prune_count": prune_count,
            "total_kept": total_kept,
            "compression_ratio": compression_ratio,
        })

    print(f"  Processed {len(results)} samples")
    print()

    # ---------------------------------------------------------------
    # 4. Print statistics
    # ---------------------------------------------------------------
    complexities = [r["complexity"] for r in results]
    total_kept_list = [r["total_kept"] for r in results]
    keep_counts = [r["keep_count"] for r in results]
    merge_counts = [r["merge_count"] for r in results]
    prune_counts = [r["prune_count"] for r in results]
    compression_ratios = [r["compression_ratio"] for r in results]

    print("=" * 80)
    print("[3/5] COMPLEXITY DISTRIBUTION")
    print("=" * 80)
    print(f"  Min:    {min(complexities):.4f}")
    print(f"  Max:    {max(complexities):.4f}")
    print(f"  Mean:   {statistics.mean(complexities):.4f}")
    print(f"  Median: {statistics.median(complexities):.4f}")
    print(f"  Stdev:  {statistics.stdev(complexities):.4f}")
    print()

    # Complexity histogram (bucketed)
    buckets = {"[0.0, 0.2)": 0, "[0.2, 0.4)": 0, "[0.4, 0.6)": 0,
               "[0.6, 0.8)": 0, "[0.8, 1.0]": 0}
    for c in complexities:
        if c < 0.2:
            buckets["[0.0, 0.2)"] += 1
        elif c < 0.4:
            buckets["[0.2, 0.4)"] += 1
        elif c < 0.6:
            buckets["[0.4, 0.6)"] += 1
        elif c < 0.8:
            buckets["[0.6, 0.8)"] += 1
        else:
            buckets["[0.8, 1.0]"] += 1

    print("  Complexity Histogram:")
    for bucket, count in buckets.items():
        bar = "#" * count
        print(f"    {bucket}: {count:3d}  {bar}")
    print()

    # Unique complexity values
    unique_complexities = sorted(set(complexities))
    complexity_counter = Counter(complexities)
    print(f"  Unique complexity values ({len(unique_complexities)}):")
    for val in unique_complexities:
        cnt = complexity_counter[val]
        print(f"    {val:.4f}: {cnt:3d} samples")
    print()

    print("=" * 80)
    print("[4/5] TOKEN BUDGET DISTRIBUTION")
    print("=" * 80)
    print(f"  Total tokens (keep+merge):")
    print(f"    Min:    {min(total_kept_list)}")
    print(f"    Max:    {max(total_kept_list)}")
    print(f"    Mean:   {statistics.mean(total_kept_list):.1f}")
    print(f"    Median: {statistics.median(total_kept_list):.1f}")
    print(f"    Stdev:  {statistics.stdev(total_kept_list):.1f}")
    print()
    print(f"  Keep counts:")
    print(f"    Min:    {min(keep_counts)}")
    print(f"    Max:    {max(keep_counts)}")
    print(f"    Mean:   {statistics.mean(keep_counts):.1f}")
    print()
    print(f"  Merge counts:")
    print(f"    Min:    {min(merge_counts)}")
    print(f"    Max:    {max(merge_counts)}")
    print(f"    Mean:   {statistics.mean(merge_counts):.1f}")
    print()
    print(f"  Prune counts:")
    print(f"    Min:    {min(prune_counts)}")
    print(f"    Max:    {max(prune_counts)}")
    print(f"    Mean:   {statistics.mean(prune_counts):.1f}")
    print()
    print(f"  Compression ratio:")
    print(f"    Min:    {min(compression_ratios):.2%}")
    print(f"    Max:    {max(compression_ratios):.2%}")
    print(f"    Mean:   {statistics.mean(compression_ratios):.2%}")
    print()

    # ---------------------------------------------------------------
    # 5. Token budget categories
    # ---------------------------------------------------------------
    print("=" * 80)
    print("[5/5] TOKEN BUDGET CATEGORIES")
    print("=" * 80)
    cat_lt200 = [r for r in results if r["total_kept"] < 200]
    cat_200_300 = [r for r in results if 200 <= r["total_kept"] < 300]
    cat_300_400 = [r for r in results if 300 <= r["total_kept"] < 400]
    cat_400plus = [r for r in results if r["total_kept"] >= 400]

    print(f"  < 200 tokens:    {len(cat_lt200):3d} samples ({len(cat_lt200)/len(results)*100:.1f}%)")
    print(f"  200-299 tokens:  {len(cat_200_300):3d} samples ({len(cat_200_300)/len(results)*100:.1f}%)")
    print(f"  300-399 tokens:  {len(cat_300_400):3d} samples ({len(cat_300_400)/len(results)*100:.1f}%)")
    print(f"  400+ tokens:     {len(cat_400plus):3d} samples ({len(cat_400plus)/len(results)*100:.1f}%)")
    print()

    # Additional breakdown: how many get near-full budget (>450)?
    near_full = [r for r in results if r["total_kept"] >= 450]
    print(f"  >= 450 tokens (near-full): {len(near_full):3d} samples ({len(near_full)/len(results)*100:.1f}%)")
    print(f"  Baseline (no compression): 576 tokens")
    print()

    # ---------------------------------------------------------------
    # 20 Example questions with their complexity and token budget
    # ---------------------------------------------------------------
    print("=" * 80)
    print("EXAMPLE QUESTIONS (first 20 samples)")
    print("=" * 80)
    print()
    for r in results[:20]:
        q_display = r["question"][:80] + ("..." if len(r["question"]) > 80 else "")
        print(f"  [{r['idx']:3d}] Complexity={r['complexity']:.2f}  "
              f"Keep={r['keep_count']:3d} Merge={r['merge_count']:2d} "
              f"Prune={r['prune_count']:3d}  Total={r['total_kept']:3d}/{NUM_VISUAL}  "
              f"Compression={r['compression_ratio']:.1%}")
        print(f"        Q: {q_display}")

        # Show which keywords matched
        q_lower = r["question"].lower()
        matched_fine = [kw for kw in VisualTokenCompressor.FINE_KEYWORDS if kw in q_lower]
        matched_coarse = [kw for kw in VisualTokenCompressor.COARSE_KEYWORDS if kw in q_lower]
        if matched_fine:
            print(f"        FINE keywords matched: {matched_fine}")
        if matched_coarse:
            print(f"        COARSE keywords matched: {matched_coarse}")
        if not matched_fine and not matched_coarse:
            print(f"        No keywords matched -> default complexity=0.55")
        print()

    # ---------------------------------------------------------------
    # Summary / Diagnosis
    # ---------------------------------------------------------------
    print("=" * 80)
    print("DIAGNOSIS: WHY TextVQA DROPS 6%")
    print("=" * 80)
    print()

    # Count how many questions match NO fine keywords at all
    no_fine_match = 0
    for r in results:
        q_lower = r["question"].lower()
        matched_fine = [kw for kw in VisualTokenCompressor.FINE_KEYWORDS if kw in q_lower]
        if not matched_fine:
            no_fine_match += 1
    print(f"  Questions with NO fine-grained keyword match: {no_fine_match}/{len(results)} "
          f"({no_fine_match/len(results)*100:.1f}%)")
    print(f"  These get default complexity=0.55, which maps to:")
    default_keep, default_merge, default_prune = VisualTokenCompressor.compute_adaptive_budget(0.55, 576)
    default_total = default_keep + default_merge
    print(f"    keep={default_keep}, merge={default_merge}, prune={default_prune}, "
          f"total_kept={default_total}/576 ({default_total/576:.1%})")
    print()

    # What budget would complexity=0.95 give?
    max_keep, max_merge, max_prune = VisualTokenCompressor.compute_adaptive_budget(0.95, 576)
    max_total = max_keep + max_merge
    print(f"  Max complexity (0.95) budget: keep={max_keep}, merge={max_merge}, "
          f"total_kept={max_total}/576 ({max_total/576:.1%})")

    # What about forcing complexity=0.85 for all TextVQA?
    forced_keep, forced_merge, forced_prune = VisualTokenCompressor.compute_adaptive_budget(0.85, 576)
    forced_total = forced_keep + forced_merge
    print(f"  If forced complexity=0.85:    keep={forced_keep}, merge={forced_merge}, "
          f"total_kept={forced_total}/576 ({forced_total/576:.1%})")
    print()

    # Key insight
    avg_kept = statistics.mean(total_kept_list)
    print(f"  KEY FINDING:")
    print(f"  Average total_kept for TextVQA = {avg_kept:.0f}/576 ({avg_kept/576:.1%})")
    print(f"  TextVQA requires reading text in images -- it needs MOST visual tokens.")
    print(f"  Many TextVQA questions are short/simple-looking but require fine OCR,")
    print(f"  so keyword-based complexity underestimates their difficulty.")
    print()
    print(f"  RECOMMENDATION: For TextVQA-like tasks (OCR-heavy), either:")
    print(f"    1. Set a higher complexity floor (e.g., min 0.75 for OCR tasks)")
    print(f"    2. Detect OCR-heavy datasets and use r_min=300+")
    print(f"    3. Add more TextVQA-specific keywords to FINE_KEYWORDS")
    print(f"    4. Use a learned TCP predictor instead of keyword heuristics")
    print()
    print("=" * 80)
    print("Analysis complete.")


if __name__ == "__main__":
    main()
