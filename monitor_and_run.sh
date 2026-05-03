#!/bin/bash
# Monitor baseline comparison and parse results when done
LOG="/root/autodl-tmp/0205llm/TAPS-VLM/experiments/full_baseline_comparison.log"

echo "Monitoring baseline comparison experiment..."
while true; do
    # Check if the python process is still running
    if ! pgrep -f "run_baseline_comparison.py" > /dev/null 2>&1; then
        echo "Baseline comparison COMPLETED at $(date)"
        break
    fi
    
    # Show current progress
    LAST_PROGRESS=$(grep -oP "\d+/\d+" "$LOG" 2>/dev/null | tail -1)
    LAST_METHOD=$(grep -oP "--- \w+ ---" "$LOG" 2>/dev/null | tail -1)
    echo "[$(date +%H:%M:%S)] Running: $LAST_METHOD, Progress: $LAST_PROGRESS"
    
    sleep 120
done

echo ""
echo "============================================="
echo "FINAL RESULTS:"
echo "============================================="
grep -E "(--- \w+ ---|pope:|textvqa:|mmbench:|→ Average)" "$LOG"

echo ""
echo "============================================="
echo "Starting ablation study..."
echo "============================================="
cd /root/autodl-tmp/0205llm/TAPS-VLM
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python run_ablation_actual.py \
    --benchmarks pope textvqa \
    --max_samples 0 \
    --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_actual.log
