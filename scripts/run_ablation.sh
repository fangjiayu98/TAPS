#!/bin/bash
# ============================================================
# TAPS-VLM Ablation Study Script
# ============================================================
set -e

# Enable proxy
if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
fi

CHECKPOINT=${CHECKPOINT:-""}
OUTPUT_DIR=${OUTPUT_DIR:-"./experiments/ablation"}
BENCHMARK=${BENCHMARK:-"gqa"}

echo "============================================"
echo "TAPS-VLM Ablation Study"
echo "============================================"

mkdir -p ${OUTPUT_DIR}

# Ablation 1: Module Contribution Analysis
echo ""
echo "--- Ablation 1: Module Contributions ---"
python main_eval.py \
    --config configs/experiment/ablation_modules.yaml \
    --checkpoint ${CHECKPOINT} \
    --benchmarks ${BENCHMARK} \
    --output_dir ${OUTPUT_DIR}/modules \
    --ablation_mode modules

# Ablation 2: TCP Design Choices
echo ""
echo "--- Ablation 2: TCP Design ---"
python main_eval.py \
    --config configs/experiment/ablation_tcp.yaml \
    --checkpoint ${CHECKPOINT} \
    --benchmarks ${BENCHMARK} \
    --output_dir ${OUTPUT_DIR}/tcp \
    --ablation_mode tcp

# Ablation 3: Merge Ratio
echo ""
echo "--- Ablation 3: Merge Ratio ---"
python main_eval.py \
    --config configs/experiment/ablation_merge_ratio.yaml \
    --checkpoint ${CHECKPOINT} \
    --benchmarks ${BENCHMARK} \
    --output_dir ${OUTPUT_DIR}/merge_ratio \
    --ablation_mode merge_ratio

echo ""
echo "============================================"
echo "Ablation study complete!"
echo "Results saved to ${OUTPUT_DIR}"
echo "============================================"
