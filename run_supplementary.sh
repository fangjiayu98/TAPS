#!/bin/bash
# 补充实验: 在主pipeline之后运行
# 1. 层位置消融 (early_pruning + mid_pruning)
# 2. 层位置扫描 (单层剪枝在不同层)

cd /root/autodl-tmp/0205llm/TAPS-VLM
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "=== 补充实验 started at $(date) ==="

# 1. 如果主ablation已完成但缺少early/mid pruning
if [ -f experiments/ablation_actual/ablation_results.json ]; then
    echo "[补充1] 运行 early_pruning + mid_pruning 消融..."
    python run_ablation_actual.py \
        --benchmarks pope textvqa \
        --max_samples 0 \
        --configs early_pruning mid_pruning \
        --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_supplementary.log
    echo "[补充1] DONE at $(date)"
fi

echo "=== 补充实验 ALL DONE at $(date) ==="
