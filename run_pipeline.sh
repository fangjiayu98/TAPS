#!/bin/bash
# Optimized experiment pipeline for A-conference
# Waits for corrected comparison, then runs experiments in priority order

cd /root/autodl-tmp/0205llm/TAPS-VLM
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "=== EXPERIMENT PIPELINE started at $(date) ==="
echo ""

# Wait for corrected comparison to finish
echo "Waiting for corrected comparison to finish..."
while pgrep -f "run_corrected_comparison.py" > /dev/null 2>&1; do
    PROGRESS=$(grep -oP "\d+/\d+" experiments/corrected_comparison.log 2>/dev/null | tail -1)
    METHOD=$(grep -oP "^--- \w+ ---" experiments/corrected_comparison.log 2>/dev/null | tail -1)
    COMPLETED=$(grep -c "→ Average" experiments/corrected_comparison.log 2>/dev/null)
    echo "[$(date +%H:%M:%S)] $METHOD Progress: $PROGRESS, Completed methods: $COMPLETED/2"
    sleep 120
done
echo "Corrected comparison DONE at $(date)"
echo ""

# Step 1: Multi-ratio (MOST CRITICAL for A-conference main table)
echo "============================================================"
echo "[1/3] MULTI-RATIO COMPARISON (0.35 + 0.65)"
echo "============================================================"
echo "Started at $(date)"
python run_multi_ratio.py \
    --max_samples 0 \
    --benchmarks pope textvqa mmbench \
    --ratios 0.35 0.50 0.65 \
    --skip_ratios 0.50 \
    --merge_existing experiments/full_baseline_comparison/baseline_comparison.json \
    --output_dir experiments/multi_ratio 2>&1 | tee experiments/multi_ratio.log
echo "[1/3] MULTI-RATIO DONE at $(date)"
echo ""

# Step 2: Ablation study (essential configs)
echo "============================================================"
echo "[2/3] ABLATION STUDY"
echo "============================================================"
echo "Started at $(date)"
python run_ablation_actual.py \
    --benchmarks pope textvqa \
    --max_samples 0 \
    --configs full_taps no_tcp no_context_distill no_accumulated no_vit_prior single_stage \
    --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_actual.log
echo "[2/3] ABLATION DONE at $(date)"
echo ""

# Step 3: Efficiency analysis (fast)
echo "============================================================"
echo "[3/3] EFFICIENCY ANALYSIS"
echo "============================================================"
echo "Started at $(date)"
python run_efficiency_analysis.py \
    --num_samples 200 \
    --output_dir experiments/efficiency 2>&1 | tee experiments/efficiency.log
echo "[3/3] EFFICIENCY DONE at $(date)"
echo ""

echo "============================================="
echo "ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================="
