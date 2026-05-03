#!/bin/bash
# Post-pipeline: 等待主pipeline完成，运行补充实验，生成论文材料
cd /root/autodl-tmp/0205llm/TAPS-VLM
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "=== POST-PIPELINE started at $(date) ==="

# 等待主pipeline完成
echo "Waiting for main pipeline (run_pipeline.sh) to finish..."
while pgrep -f "run_pipeline.sh" > /dev/null 2>&1; do
    # Check multi-ratio progress
    MR_COUNT=$(python3 -c "import json; d=json.load(open('experiments/multi_ratio/multi_ratio_results.json')); print(len(d))" 2>/dev/null || echo "?")
    # Check if ablation started
    ABL=$(pgrep -f "run_ablation_actual.py" > /dev/null 2>&1 && echo "RUNNING" || echo "waiting")
    EFF=$(pgrep -f "run_efficiency_analysis.py" > /dev/null 2>&1 && echo "RUNNING" || echo "waiting")
    echo "[$(date +%H:%M:%S)] multi_ratio=$MR_COUNT/18, ablation=$ABL, efficiency=$EFF"
    sleep 300
done
echo "Main pipeline DONE at $(date)"

# 检查消融结果
if [ -f experiments/ablation_actual/ablation_results.json ]; then
    # 运行补充消融 (early_pruning + mid_pruning)
    HAS_EARLY=$(python3 -c "import json; d=json.load(open('experiments/ablation_actual/ablation_results.json')); print('early_pruning' in d)" 2>/dev/null)
    if [ "$HAS_EARLY" != "True" ]; then
        echo ""
        echo "============================================================"
        echo "[补充] 层位置消融: early_pruning + mid_pruning"
        echo "============================================================"
        python run_ablation_actual.py \
            --benchmarks pope textvqa \
            --max_samples 0 \
            --configs early_pruning mid_pruning \
            --output_dir experiments/ablation_actual 2>&1 | tee experiments/ablation_layer_position.log
        echo "[补充] 层位置消融 DONE at $(date)"
    else
        echo "early_pruning already in ablation results, skipping"
    fi
else
    echo "WARNING: ablation results not found!"
fi

echo ""
echo "============================================="
echo "ALL EXPERIMENTS COMPLETE at $(date)"
echo "============================================="

# 生成结果摘要
python3 << 'SUMMARY'
import json, os

print("\n" + "=" * 60)
print("实验结果完整摘要")
print("=" * 60)

# 1. Multi-ratio
if os.path.exists("experiments/multi_ratio/multi_ratio_results.json"):
    with open("experiments/multi_ratio/multi_ratio_results.json") as f:
        mr = json.load(f)
    print(f"\n多比例实验: {len(mr)} 个结果")
    methods = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    ratios = [0.35, 0.50, 0.65]
    for m in methods:
        vals = []
        for r in ratios:
            k = f"{m}@{r:.2f}"
            if k in mr:
                vals.append(f"{mr[k]['avg_accuracy']:.1f}%({mr[k]['avg_tokens']:.0f}t)")
            else:
                vals.append("N/A")
        print(f"  {m:<18} 35%={vals[0]:>15} 50%={vals[1]:>15} 65%={vals[2]:>15}")

# 2. Ablation
if os.path.exists("experiments/ablation_actual/ablation_results.json"):
    with open("experiments/ablation_actual/ablation_results.json") as f:
        abl = json.load(f)
    print(f"\n消融实验: {len(abl)} 个配置")
    for name, data in sorted(abl.items()):
        pope = data.get("benchmarks", {}).get("pope", {}).get("accuracy", "N/A")
        tvqa = data.get("benchmarks", {}).get("textvqa", {}).get("accuracy", "N/A")
        print(f"  {name:<25} POPE={pope}%, TextVQA={tvqa}%")

# 3. Efficiency
if os.path.exists("experiments/efficiency/efficiency_results.json"):
    with open("experiments/efficiency/efficiency_results.json") as f:
        eff = json.load(f)
    print(f"\n效率分析: {len(eff)} 个方法")
    for name, data in sorted(eff.items()):
        lat = data.get("latency", {}).get("mean_ms", "N/A")
        mem = data.get("memory", {}).get("peak_mb", "N/A")
        print(f"  {name:<18} latency={lat}ms, peak_mem={mem}MB")

print("\n" + "=" * 60)
SUMMARY
