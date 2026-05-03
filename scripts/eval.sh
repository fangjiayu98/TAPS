#!/bin/bash
# ============================================================
# TAPS-VLM Evaluation Script
# ============================================================
set -e

# Enable proxy
if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
fi

# Configuration
CHECKPOINT=${CHECKPOINT:-""}
CONFIG=${CONFIG:-"configs/base.yaml"}
OUTPUT_DIR=${OUTPUT_DIR:-"./experiments/results"}
BENCHMARKS=${BENCHMARKS:-"gqa,textvqa,pope,mmbench"}
BATCH_SIZE=${BATCH_SIZE:-8}

echo "============================================"
echo "TAPS-VLM Evaluation"
echo "Checkpoint: ${CHECKPOINT}"
echo "Benchmarks: ${BENCHMARKS}"
echo "Output: ${OUTPUT_DIR}"
echo "============================================"

mkdir -p ${OUTPUT_DIR}

python main_eval.py \
    --config ${CONFIG} \
    --checkpoint ${CHECKPOINT} \
    --benchmarks ${BENCHMARKS} \
    --output_dir ${OUTPUT_DIR} \
    --batch_size ${BATCH_SIZE} \
    "$@" \
    2>&1 | tee ${OUTPUT_DIR}/eval_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "Evaluation complete! Results saved to ${OUTPUT_DIR}"
