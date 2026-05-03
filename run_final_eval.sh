#!/bin/bash
# TAPS-VLM Final Evaluation Script
# Runs comprehensive evaluation on POPE and TextVQA

source /etc/network_turbo 2>/dev/null || true

echo "=========================================="
echo "TAPS-VLM Final Evaluation"
echo "Started at: $(date)"
echo "=========================================="

# Create output directory
mkdir -p experiments/final_eval

# Run evaluation with 1000 samples
python run_real_eval.py \
    --model_path ./models/llava-hf/llava-1.5-7b-hf \
    --data_dir ./data \
    --output_dir ./experiments/final_eval \
    --benchmarks pope textvqa \
    --methods none taps_vlm fastv \
    --max_samples 1000 \
    2>&1 | tee experiments/final_eval/eval_log.txt

echo ""
echo "=========================================="
echo "Evaluation completed at: $(date)"
echo "Results:"
echo "=========================================="

cat experiments/final_eval/real_eval_results.txt

# Also run ablation study
echo ""
echo "Starting ablation study..."

mkdir -p experiments/ablation

python run_ablation.py \
    --model_path ./models/llava-hf/llava-1.5-7b-hf \
    --data_dir ./data \
    --output_dir ./experiments/ablation \
    --max_samples 300 \
    2>&1 | tee experiments/ablation/ablation_log.txt

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "Final results: experiments/final_eval/real_eval_results.txt"
echo "Ablation results: experiments/ablation/ablation_results.txt"
echo "=========================================="
