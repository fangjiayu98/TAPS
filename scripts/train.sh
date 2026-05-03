#!/bin/bash
# ============================================================
# TAPS-VLM Training Script
# ============================================================
set -e

# Enable proxy
if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
fi

# Default configuration
CONFIG=${CONFIG:-"configs/base.yaml"}
OUTPUT_DIR=${OUTPUT_DIR:-"./experiments"}
NUM_GPUS=${NUM_GPUS:-1}
MASTER_PORT=${MASTER_PORT:-29500}

echo "============================================"
echo "TAPS-VLM Training"
echo "Config: ${CONFIG}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "============================================"

# Create output directory
mkdir -p ${OUTPUT_DIR}/logs
mkdir -p ${OUTPUT_DIR}/checkpoints

# Single GPU training
if [ ${NUM_GPUS} -eq 1 ]; then
    python main_train.py \
        --config ${CONFIG} \
        --output_dir ${OUTPUT_DIR} \
        "$@" \
        2>&1 | tee ${OUTPUT_DIR}/logs/train_$(date +%Y%m%d_%H%M%S).log
else
    # Multi-GPU training with torchrun
    torchrun \
        --nproc_per_node=${NUM_GPUS} \
        --master_port=${MASTER_PORT} \
        main_train.py \
        --config ${CONFIG} \
        --output_dir ${OUTPUT_DIR} \
        --ddp \
        "$@" \
        2>&1 | tee ${OUTPUT_DIR}/logs/train_$(date +%Y%m%d_%H%M%S).log
fi

echo ""
echo "Training complete! Results saved to ${OUTPUT_DIR}"
