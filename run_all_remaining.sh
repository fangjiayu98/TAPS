#!/bin/bash
# Master script: run all remaining experiments for A-conference
# Order: multi-ratio → ablation → efficiency → additional benchmarks

cd /root/autodl-tmp/0205llm/TAPS-VLM
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "=== STARTING ALL REMAINING EXPERIMENTS at $(date) ==="

# Step 1: Multi-ratio (MOST CRITICAL)
# Skip 0.50 since we already have full results for that
echo ""
echo "=== [1/4] MULTI-RATIO COMPARISON (0.35, 0.65) ==="
echo "=== Started at $(date) ==="
python run_multi_ratio.py \
    --max_samples 0 \
    --benchmarks pope textvqa mmbench \
    --ratios 0.35 0.50 0.65 \
    --skip_ratios 0.50 \
    --merge_existing experiments/full_baseline_comparison/baseline_comparison.json \
    --output_dir experiments/multi_ratio 2>&1 | tee experiments/multi_ratio.log

echo ""
echo "=== [1/4] MULTI-RATIO COMPLETE at $(date) ==="

# Step 2: Ablation study (essential configs only)
echo ""
echo "=== [2/4] ABLATION STUDY ==="
echo "=== Started at $(date) ==="
python run_ablation_actual.py \
    --benchmarks pope textvqa \
    --max_samples 0 \
    --configs full_taps no_tcp no_context_distill no_accumulated no_vit_prior single_stage \
    --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_actual.log

echo ""
echo "=== [2/4] ABLATION COMPLETE at $(date) ==="

# Step 3: Efficiency analysis (fast)
echo ""
echo "=== [3/4] EFFICIENCY ANALYSIS ==="
echo "=== Started at $(date) ==="
python run_efficiency_analysis.py \
    --num_samples 200 \
    --output_dir experiments/efficiency 2>&1 | tee experiments/efficiency.log

echo ""
echo "=== [3/4] EFFICIENCY COMPLETE at $(date) ==="

# Step 4: Additional benchmarks (ScienceQA) for key methods
echo ""
echo "=== [4/4] ADDITIONAL BENCHMARKS (ScienceQA) ==="
echo "=== Started at $(date) ==="
python run_comprehensive.py \
    --phase additional_benchmarks \
    --output_dir experiments/additional 2>&1 | tee experiments/additional_benchmarks.log

echo ""
echo "=== [4/4] ADDITIONAL BENCHMARKS COMPLETE at $(date) ==="

echo ""
echo "============================================="
echo "ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================="
