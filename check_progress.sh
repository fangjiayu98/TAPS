#!/bin/bash
echo "=== TAPS-VLM Experiment Progress ==="
echo "Time: $(date)"
echo ""

# Check running processes
echo "--- Running Processes ---"
ps aux | grep "python.*run_" | grep -v grep | awk '{print $2, $10, $11}'

# Check GPU
echo ""
echo "--- GPU Status ---"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null

# Check latest log entries
echo ""
echo "--- Latest Progress (all_remaining.log) ---"
grep "^\d" experiments/all_remaining.log 2>/dev/null | grep "\[INFO\]" | tail -5

# Check completed results
echo ""
echo "--- Completed Results ---"
for f in experiments/a_conference_complete/*/; do
    if [ -d "$f" ]; then
        name=$(basename $f)
        files=$(ls $f/*.json 2>/dev/null | wc -l)
        echo "  $name: $files result files"
    fi
done
