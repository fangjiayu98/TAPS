#!/bin/bash
cd /root/autodl-tmp/0205llm/TAPS-VLM
RESULT_FILE="experiments/multi_ratio/multi_ratio_results.json"
while true; do
    count=$(python3 -c "import json; d=json.load(open('$RESULT_FILE')); print(len(d))" 2>/dev/null || echo "0")
    echo "[$(date)] Results count: $count/18"
    if [ "$count" -ge 18 ]; then
        echo "=== 多比例实验全部完成! ==="
        python3 -c "
import json
d=json.load(open('$RESULT_FILE'))
methods=['baseline','fastv','sparsevlm','pyramiddrop','taps_fixed','taps_adaptive']
ratios=[0.35,0.50,0.65]
print(f'{'Method':<18} {'35%':>10} {'50%':>10} {'65%':>10}')
print('-'*50)
for m in methods:
    vals = []
    for r in ratios:
        k = f'{m}@{r:.2f}'
        if k in d:
            vals.append(f'{d[k][\"avg_accuracy\"]:.1f}%')
        else:
            vals.append('N/A')
    print(f'{m:<18} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}')
"
        break
    fi
    sleep 300  # 5 min interval
done
