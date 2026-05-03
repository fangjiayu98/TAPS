#!/bin/bash
LOG="/root/autodl-tmp/0205llm/TAPS-VLM/experiments/full_baseline_comparison.log"
cd /root/autodl-tmp/0205llm/TAPS-VLM

echo "=== Monitoring baseline comparison ==="
while pgrep -f "run_baseline_comparison.py" > /dev/null 2>&1; do
    PROGRESS=$(grep -oP "\d+/\d+" "$LOG" 2>/dev/null | tail -1)
    METHOD=$(grep -oP "^--- \w+ ---" "$LOG" 2>/dev/null | tail -1)
    COMPLETED=$(grep -c "→ Average" "$LOG" 2>/dev/null)
    echo "[$(date +%H:%M:%S)] Running: $METHOD, Progress: $PROGRESS, Completed: $COMPLETED/6"
    sleep 300
done

echo ""
echo "=== BASELINE COMPARISON COMPLETE at $(date) ==="
echo ""

# Step 1: Run corrected PyramidDrop comparison
echo "=== Starting corrected comparison ==="
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python run_corrected_comparison.py \
    --max_samples 0 \
    --benchmarks pope textvqa mmbench \
    --keep_ratios 0.50 \
    --methods pyramiddrop late_single_l24 \
    --output_dir experiments/corrected_comparison 2>&1 | tee experiments/corrected_comparison.log

echo ""
echo "=== Starting ablation study (essential configs only) ==="
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python run_ablation_actual.py \
    --benchmarks pope textvqa \
    --max_samples 0 \
    --configs full_taps no_tcp no_context_distill no_accumulated no_vit_prior single_stage \
    --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_actual.log

echo ""
echo "=== Starting efficiency analysis ==="
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python run_efficiency_analysis.py \
    --num_samples 200 \
    --output_dir experiments/efficiency 2>&1 | tee experiments/efficiency.log

echo "=== ALL EXPERIMENTS COMPLETE at $(date) ==="
