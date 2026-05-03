#!/bin/bash
cd /root/autodl-tmp/0205llm/TAPS-VLM

while true; do
    echo ""
    echo "=== $(date) ==="
    
    # Multi-ratio status
    MR_FILE="experiments/multi_ratio/multi_ratio_results.json"
    if [ -f "$MR_FILE" ]; then
        MR_COUNT=$(python3 -c "import json; print(len(json.load(open('$MR_FILE'))))" 2>/dev/null)
        echo "多比例: $MR_COUNT/18"
        
        # Show any new results (compare with known 12)
        python3 -c "
import json
d = json.load(open('$MR_FILE'))
known = {'baseline@0.50','fastv@0.50','sparsevlm@0.50','pyramiddrop@0.50','taps_fixed@0.50','taps_adaptive@0.50','taps_adaptive@0.35','taps_adaptive@0.65','baseline@0.35','baseline@0.65','fastv@0.35','sparsevlm@0.35'}
new = set(d.keys()) - known
for k in sorted(new):
    v = d[k]
    print(f'  NEW: {k}: avg={v[\"avg_accuracy\"]:.1f}%, tokens={v[\"avg_tokens\"]:.0f}')
" 2>/dev/null
    fi
    
    # Ablation status
    ABL_FILE="experiments/ablation_actual/ablation_results.json"
    if [ -f "$ABL_FILE" ]; then
        ABL_COUNT=$(python3 -c "import json; print(len(json.load(open('$ABL_FILE'))))" 2>/dev/null)
        echo "消融: $ABL_COUNT 个配置"
    else
        echo "消融: 未开始"
    fi
    
    # Efficiency status
    EFF_FILE="experiments/efficiency/efficiency_results.json"
    if [ -f "$EFF_FILE" ]; then
        echo "效率: 已完成"
    else
        echo "效率: 未开始"
    fi
    
    # Process status
    MR_RUNNING=$(pgrep -f "run_multi_ratio.py" > /dev/null 2>&1 && echo "运行中" || echo "已停止")
    ABL_RUNNING=$(pgrep -f "run_ablation_actual.py" > /dev/null 2>&1 && echo "运行中" || echo "已停止")
    EFF_RUNNING=$(pgrep -f "run_efficiency_analysis.py" > /dev/null 2>&1 && echo "运行中" || echo "已停止")
    PIPE_RUNNING=$(pgrep -f "run_pipeline.sh" > /dev/null 2>&1 && echo "运行中" || echo "已停止")
    echo "进程: pipeline=$PIPE_RUNNING, multi_ratio=$MR_RUNNING, ablation=$ABL_RUNNING, efficiency=$EFF_RUNNING"
    
    # Check if all done
    if [ "$PIPE_RUNNING" = "已停止" ] && [ "$MR_RUNNING" = "已停止" ]; then
        echo ""
        echo "=== 所有实验完成! ==="
        break
    fi
    
    sleep 600  # 10 min interval
done
