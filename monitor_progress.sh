#!/bin/bash
# 实验进度监控脚本
LOG="experiments/a_conference_supplement/supplement_run2.log"

echo "========================================="
echo "  TAPS-VLM 补充实验监控 $(date '+%H:%M:%S')"
echo "========================================="

# GPU状态
echo ""
echo "--- GPU状态 ---"
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null

# 当前实验进度
echo ""
echo "--- 当前实验 ---"
# 找最近的Experiment行
grep -E "^202.*Experiment [0-9]" "$LOG" 2>/dev/null | tail -1

# 找最近的方法/基准行
grep -E "^202.*---.*---" "$LOG" 2>/dev/null | tail -1

# 找最近的完成结果
grep -E "^202.*%.*\(" "$LOG" 2>/dev/null | tail -3

# 找tqdm进度条的最后一行（实际进度）
grep -oP '\S+:\s+\d+%\|[^|]*\|\s+\d+/\d+' "$LOG" 2>/dev/null | tail -1

# 已完成的实验
echo ""
echo "--- 已完成的实验 ---"
grep -E "COMPLETED|SUCCESS|FAILED" "$LOG" 2>/dev/null | tail -10

# 结果文件
echo ""
echo "--- 结果文件 ---"
find experiments/a_conference_supplement -name "*.json" -newer "$LOG" -exec ls -lh {} \; 2>/dev/null | head -10
find experiments/a_conference_supplement -name "*.json" -exec ls -lh {} \; 2>/dev/null | head -15
