#!/bin/bash
# Run all remaining experiments in sequence after current ones finish.
# This script:
# 1. Waits for supplementary experiments (PID 651928) to finish
# 2. Waits for no_context_distill rerun (PID 653344) to finish
# 3. Runs fair baseline comparison (FastV/SparseVLM without TAPS features)
# 4. Generates final comprehensive analysis

set -e
cd /root/autodl-tmp/0205llm/TAPS-VLM
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "=== Remaining Experiments Scheduler ==="
echo "Started at $(date)"

# Step 1: Wait for supplementary experiments
echo ""
echo "Step 1: Waiting for supplementary experiments (PID 651928)..."
while kill -0 651928 2>/dev/null; do
    sleep 120
    echo "  $(date): supplementary still running..."
done
echo "  Supplementary experiments finished at $(date)"

# Step 2: Wait for no_context_distill rerun
echo ""
echo "Step 2: Waiting for no_context_distill rerun (PID 653344)..."
while kill -0 653344 2>/dev/null; do
    sleep 60
    echo "  $(date): no_context_distill rerun still running..."
done
echo "  no_context_distill rerun finished at $(date)"
sleep 30  # Brief pause between GPU-heavy tasks

# Step 3: Fair baseline comparison
echo ""
echo "Step 3: Running fair baseline comparison..."
echo "  This compares FastV/SparseVLM with and without TAPS-specific features"
python rerun_fair_baselines.py \
    --ratios 0.50 \
    --benchmarks pope textvqa mmbench \
    --max_samples 0 \
    2>&1 | tee experiments/fair_baselines/fair_baselines.log

echo "  Fair baselines done at $(date)"

# Step 4: Generate final analysis
echo ""
echo "Step 4: Generating final analysis..."
python generate_final_analysis.py 2>&1 | tee experiments/final_analysis_report.txt

echo ""
echo "=== All remaining experiments completed at $(date) ==="
echo "Check experiments/fair_baselines/fair_comparison.json for fair baseline results"
echo "Check experiments/final_analysis_report.txt for overall assessment"
