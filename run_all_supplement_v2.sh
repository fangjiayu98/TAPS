#!/bin/bash
# ============================================================================
# TAPS-VLM: Complete A-Conference Supplementary Experiment Runner
# ============================================================================
#
# This script:
# 1. Waits for any currently running GPU process to finish
# 2. Runs all supplementary experiments in priority order
# 3. Generates paper-ready figures and tables
#
# Usage:
#   bash run_all_supplement_v2.sh              # Run everything
#   bash run_all_supplement_v2.sh --no-wait    # Skip waiting for GPU
#   nohup bash run_all_supplement_v2.sh &      # Run in background
# ============================================================================

set -e
cd "$(dirname "$0")"

export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LOG_DIR="experiments/supplement_v3"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/runner.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log "=========================================="
log "TAPS-VLM Supplement Runner Started"
log "=========================================="

# Step 0: Wait for GPU to be free
if [ "$1" != "--no-wait" ]; then
    log "Checking for running GPU processes..."
    while true; do
        GPU_PROCS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
        if [ "$GPU_PROCS" -eq 0 ]; then
            log "GPU is free. Proceeding."
            break
        fi
        log "GPU busy ($GPU_PROCS processes). Waiting 60s..."
        sleep 60
    done
fi

# Step 1: Run TCP behavior analysis (no GPU needed)
log "Phase 0: TCP Behavior Analysis (CPU-only)..."
python run_full_supplement.py --experiments 8 2>&1 | tee -a "$LOG_FILE"

# Step 2: Critical experiments (Phase 1)
log "Phase 1: Critical Experiments..."

log "  Exp 4: Efficiency Profiling..."
python run_full_supplement.py --experiments 4 --benchmarks pope 2>&1 | tee -a "$LOG_FILE"

log "  Exp 2: High Compression Ablation..."
python run_full_supplement.py --experiments 2 --benchmarks pope textvqa mmbench 2>&1 | tee -a "$LOG_FILE"

log "  Exp 1: Bootstrap CI..."
python run_full_supplement.py --experiments 1 --benchmarks pope textvqa mmbench 2>&1 | tee -a "$LOG_FILE"

# Step 3: Strengthening experiments (Phase 2)
log "Phase 2: Strengthening Experiments..."

log "  Exp 5: Task-Type Analysis..."
python run_full_supplement.py --experiments 5 --benchmarks pope textvqa mmbench 2>&1 | tee -a "$LOG_FILE"

log "  Exp 7: Multi-Seed Robustness..."
python run_full_supplement.py --experiments 7 --benchmarks pope 2>&1 | tee -a "$LOG_FILE"

log "  Exp 3: Pareto Frontier..."
python run_full_supplement.py --experiments 3 --benchmarks pope textvqa mmbench 2>&1 | tee -a "$LOG_FILE"

# Step 4: Polish experiments (Phase 3)
log "Phase 3: Polish Experiments..."

log "  Exp 9: Qualitative Cases..."
python run_full_supplement.py --experiments 9 --benchmarks pope textvqa 2>&1 | tee -a "$LOG_FILE"

log "  Exp 10: Compression Curves..."
python run_full_supplement.py --experiments 10 --benchmarks pope textvqa 2>&1 | tee -a "$LOG_FILE"

# Step 5: 13B Model (Phase 2, separate due to model loading)
if [ -d "./models/llava-hf/llava-1.5-13b-hf" ]; then
    log "  Exp 6: Cross-Model 13B..."
    python run_full_supplement.py --experiments 6 2>&1 | tee -a "$LOG_FILE"
else
    log "  Exp 6: 13B model not found, skipping."
fi

# Step 6: Generate paper assets
log "Generating paper figures and tables..."
python generate_paper_assets.py --results_dir experiments/supplement_v3 2>&1 | tee -a "$LOG_FILE"

# Done
log "=========================================="
log "ALL EXPERIMENTS COMPLETED"
log "=========================================="
log "Results: experiments/supplement_v3/"
log "Figures: paper_figures_v3/"
log "=========================================="
