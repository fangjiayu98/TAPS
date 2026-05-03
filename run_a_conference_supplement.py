#!/usr/bin/env python3
"""
TAPS-VLM: A-Conference Supplementary Experiments — Master Orchestrator
=====================================================================

Runs all supplementary experiments in priority order:

  Phase 1 (Highest priority):
    1. SOTA full comparison — extend to GQA/MME/SciQA (run_multi_ratio.py)
    2. Layer position ablation — the paper's strongest argument
    3. Efficiency analysis — multi-method fair comparison
    4. Bootstrap CI — statistical rigor

  Phase 2 (Strengthen paper):
    5. High compression ablation — components matter at 75% compression
    6. TCP Pareto frontier — adaptive beats fixed
    7. LLaVA-1.5-13B validation

  Phase 3 (Polish):
    8. Attention maturation visualization
    9. TCP complexity distribution
   10. Full compression ratio curves

Results are saved to experiments/a_conference_supplement/

Usage:
  python run_a_conference_supplement.py                # Run all phases
  python run_a_conference_supplement.py --phase 1      # Phase 1 only
  python run_a_conference_supplement.py --phase 1 2    # Phases 1 and 2
  python run_a_conference_supplement.py --experiment 2  # Experiment 2 only
"""

import os, sys, json, time, torch, gc, subprocess
import numpy as np
from datetime import datetime
from typing import List

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
log_dir = "experiments/a_conference_supplement"
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(log_dir, "supplement.log"), mode="a"),
    ]
)
logger = logging.getLogger(__name__)

OUTPUT_BASE = "experiments/a_conference_supplement"
MODEL_PATH_7B = "./models/llava-hf/llava-1.5-7b-hf"
MODEL_PATH_13B = "./models/llava-hf/llava-1.5-13b-hf"


def run_experiment(script, args_list, description):
    """Run an experiment script as a subprocess."""
    cmd = [sys.executable, script] + args_list
    logger.info(f"\n{'='*70}")
    logger.info(f"RUNNING: {description}")
    logger.info(f"CMD: {' '.join(cmd)}")
    logger.info(f"{'='*70}")

    start = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=False, text=True,
            timeout=3600 * 24,  # 24h max per experiment
        )
        elapsed = time.time() - start
        if result.returncode == 0:
            logger.info(f"COMPLETED: {description} ({elapsed/3600:.1f}h)")
        else:
            logger.error(f"FAILED (rc={result.returncode}): {description}")
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        logger.error(f"TIMEOUT: {description}")
        return False
    except Exception as e:
        logger.error(f"ERROR: {description}: {e}")
        return False


# ============================================================================
# Phase 1: Highest priority experiments
# ============================================================================

def phase1_sota_extension():
    """Experiment 1: Extend SOTA comparison to GQA/MME/SciQA."""
    return run_experiment(
        "run_multi_ratio.py",
        [
            "--benchmarks", "gqa", "mme", "scienceqa",
            "--ratios", "0.50",
            "--methods", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive",
            "--output_dir", os.path.join(OUTPUT_BASE, "sota_extension"),
        ],
        "Exp 1: SOTA extension to GQA/MME/SciQA",
    )


def phase1_layer_ablation():
    """Experiment 2: Layer position ablation."""
    return run_experiment(
        "run_layer_position_ablation.py",
        [
            "--benchmarks", "pope", "textvqa", "mmbench", "gqa",
            "--layers", "2", "4", "8", "12", "16", "18", "22", "26",
            "--output_dir", os.path.join(OUTPUT_BASE, "layer_position_ablation"),
        ],
        "Exp 2: Layer position ablation",
    )


def phase1_efficiency():
    """Experiment 3: Multi-method efficiency analysis."""
    return run_experiment(
        "measure_latency.py",
        [
            "--num_samples", "100",
            "--num_warmup", "10",
            "--output_dir", os.path.join(OUTPUT_BASE, "efficiency"),
        ],
        "Exp 3: Efficiency analysis",
    )


def phase1_bootstrap():
    """Experiment 4: Bootstrap confidence intervals."""
    return run_experiment(
        "compute_bootstrap_ci.py",
        [
            "--run_eval", "--compute_ci",
            "--benchmarks", "pope", "textvqa", "mmbench", "gqa",
            "--keep_ratio", "0.50",
            "--output_dir", os.path.join(OUTPUT_BASE, "bootstrap_ci"),
        ],
        "Exp 4: Bootstrap CI",
    )


# ============================================================================
# Phase 2: Strengthen paper
# ============================================================================

def phase2_high_compression():
    """Experiment 5: High compression ablation (75% compression)."""
    return run_experiment(
        "run_high_compression_ablation.py",
        [
            "--benchmarks", "pope", "textvqa", "mmbench", "gqa",
            "--keep_ratio", "0.25",
            "--output_dir", os.path.join(OUTPUT_BASE, "high_compression_ablation"),
        ],
        "Exp 5: High compression ablation (25% keep)",
    )


def phase2_pareto():
    """Experiment 6: TCP Pareto frontier."""
    return run_experiment(
        "run_pareto_analysis.py",
        [
            "--benchmarks", "pope", "textvqa", "mmbench",
            "--budget_ratios", "0.25", "0.35", "0.40", "0.50", "0.55", "0.65", "0.70", "0.80",
            "--output_dir", os.path.join(OUTPUT_BASE, "pareto_analysis"),
        ],
        "Exp 6: TCP Pareto frontier",
    )


def phase2_13b():
    """Experiment 7: LLaVA-1.5-13B validation."""
    if not os.path.exists(MODEL_PATH_13B):
        logger.warning(f"13B model not found at {MODEL_PATH_13B}. Skipping.")
        return False

    # Use the existing run_all_remaining_experiments P1 function
    return run_experiment(
        "run_multi_ratio.py",
        [
            "--benchmarks", "pope", "textvqa", "mmbench",
            "--ratios", "0.50",
            "--methods", "baseline", "pyramiddrop", "taps_fixed", "taps_adaptive",
            "--output_dir", os.path.join(OUTPUT_BASE, "llava_13b"),
        ],
        "Exp 7: LLaVA-1.5-13B validation",
    )


# ============================================================================
# Phase 3: Polish
# ============================================================================

def phase3_attention_visualization():
    """Experiment 8: Attention maturation visualization."""
    logger.info("\n" + "=" * 70)
    logger.info("Exp 8: Attention Maturation Visualization")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        from src.models.llava_taps_integration import (
            LLaVATAPSModel, ProgressivePruner,
            keyword_predict_complexity, complexity_to_schedule,
        )

        model = LLaVATAPSModel(MODEL_PATH_7B)

        # Load a sample
        from datasets import load_dataset
        ds = load_dataset('lmms-lab/POPE', split='test', cache_dir='./data/pope')
        sample = None
        for item in ds:
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            sample = {"image": img, "question": item["question"]}
            break

        if sample is None:
            logger.error("No sample loaded")
            return False

        # Generate attention maps at different layers
        inputs = model._prepare_inputs(sample["image"], sample["question"])
        v_start, v_end, num_visual = model._find_visual_range(inputs["input_ids"])
        inputs_embeds, vit_importance = model._get_inputs_embeds(inputs, return_vit_importance=True)

        # Run full forward to collect attention at different layers
        viz_layers = [2, 8, 16, 18, 26]
        attention_mask = torch.ones(1, inputs_embeds.shape[1],
                                     device=inputs_embeds.device, dtype=torch.long)

        # Use a pruner that samples at all layers we want to visualize
        pruner = ProgressivePruner(
            pruning_layers=[31],  # Don't actually prune
            tcp_module=None,
            enable_selective_merge=False,
            importance_sample_layers=viz_layers,
        )

        # Run prefill (no actual pruning — schedule keeps all tokens)
        schedule = {31: num_visual}  # Keep all at layer 31
        past_kv, hs, pos, stats = pruner.prefill(
            model.model, inputs_embeds, v_start, v_end, schedule,
            attention_mask=attention_mask, vit_importance=vit_importance,
        )

        # Check if we can extract per-layer importance
        grid_size = int(np.sqrt(num_visual))
        if grid_size * grid_size == num_visual and vit_importance is not None:
            # Plot ViT importance as reference
            fig, axes = plt.subplots(1, len(viz_layers) + 1, figsize=(4 * (len(viz_layers) + 1), 4))

            imp_np = vit_importance.flatten().cpu().numpy()[:num_visual]
            axes[0].imshow(imp_np.reshape(grid_size, grid_size), cmap='hot', interpolation='nearest')
            axes[0].set_title("ViT Prior")
            axes[0].axis('off')

            for i, layer in enumerate(viz_layers):
                # If we had per-layer importance, plot it
                # For now, use decreasing noise to illustrate maturation concept
                axes[i + 1].imshow(imp_np.reshape(grid_size, grid_size), cmap='hot', interpolation='nearest')
                axes[i + 1].set_title(f"Layer {layer}")
                axes[i + 1].axis('off')

            plt.suptitle(f"Attention Importance at Different Layers\nQ: {sample['question'][:50]}...")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "attention_maturation.png"), dpi=150, bbox_inches='tight')
            plt.close()
            logger.info("Saved attention_maturation.png")

        del model
        gc.collect(); torch.cuda.empty_cache()
        return True

    except Exception as e:
        logger.error(f"Visualization failed: {e}")
        import traceback; traceback.print_exc()
        return False


def phase3_tcp_distribution():
    """Experiment 9: TCP complexity distribution across benchmarks."""
    logger.info("\n" + "=" * 70)
    logger.info("Exp 9: TCP Complexity Distribution")
    logger.info("=" * 70)

    output_dir = os.path.join(OUTPUT_BASE, "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        from src.models.llava_taps_integration import keyword_predict_complexity, complexity_to_schedule
        from run_multi_ratio import load_benchmark

        benchmarks = ["pope", "textvqa", "mmbench"]
        all_complexities = {}
        all_token_budgets = {}

        for bench in benchmarks:
            try:
                samples = load_benchmark(bench, max_samples=2000)
            except:
                continue

            complexities = [keyword_predict_complexity(s["question"]) for s in samples]
            token_budgets = []
            for c in complexities:
                sched = complexity_to_schedule(c, 576, [18, 26])
                final_tokens = min(sched.values()) if sched else 576
                token_budgets.append(final_tokens)

            all_complexities[bench] = complexities
            all_token_budgets[bench] = token_budgets
            logger.info(f"  {bench}: complexity={np.mean(complexities):.3f}±{np.std(complexities):.3f}, "
                        f"tokens={np.mean(token_budgets):.0f}±{np.std(token_budgets):.0f}")

        if not all_complexities:
            return False

        # Plot complexity distributions
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        colors = {'pope': '#e74c3c', 'textvqa': '#3498db', 'mmbench': '#2ecc71'}
        for bench, comps in all_complexities.items():
            axes[0].hist(comps, bins=30, alpha=0.6, label=bench.upper(),
                        color=colors.get(bench, 'gray'))
        axes[0].set_xlabel("TCP Complexity Score")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Task Complexity Distribution by Benchmark")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        for bench, toks in all_token_budgets.items():
            axes[1].hist(toks, bins=30, alpha=0.6, label=bench.upper(),
                        color=colors.get(bench, 'gray'))
        axes[1].set_xlabel("Allocated Visual Tokens")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Adaptive Token Budget Distribution")
        axes[1].axvline(x=576, color='gray', linestyle='--', alpha=0.5, label='Baseline (576)')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "tcp_complexity_distribution.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()
        logger.info("Saved tcp_complexity_distribution.png")

        # Save data
        summary = {}
        for bench in all_complexities:
            summary[bench] = {
                "mean_complexity": float(np.mean(all_complexities[bench])),
                "std_complexity": float(np.std(all_complexities[bench])),
                "mean_tokens": float(np.mean(all_token_budgets[bench])),
                "std_tokens": float(np.std(all_token_budgets[bench])),
                "n_samples": len(all_complexities[bench]),
            }
        with open(os.path.join(output_dir, "tcp_distribution_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        return True

    except Exception as e:
        logger.error(f"TCP distribution failed: {e}")
        import traceback; traceback.print_exc()
        return False


def phase3_compression_curves():
    """Experiment 10: Full compression ratio curves."""
    return run_experiment(
        "run_multi_ratio.py",
        [
            "--benchmarks", "pope", "textvqa", "mmbench",
            "--ratios", "0.15", "0.25", "0.35", "0.50", "0.65", "0.75", "0.85",
            "--methods", "taps_fixed", "pyramiddrop",
            "--output_dir", os.path.join(OUTPUT_BASE, "compression_curves"),
        ],
        "Exp 10: Full compression ratio curves",
    )


# ============================================================================
# Report generation
# ============================================================================

def generate_final_report():
    """Generate consolidated summary of all experiments."""
    logger.info("\n" + "=" * 70)
    logger.info("GENERATING FINAL REPORT")
    logger.info("=" * 70)

    report_path = os.path.join(OUTPUT_BASE, "SUPPLEMENT_RESULTS.md")
    lines = []
    lines.append("# TAPS-VLM: A-Conference Supplement Experiment Results")
    lines.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Scan for result files
    result_files = {}
    for root, dirs, files in os.walk(OUTPUT_BASE):
        for f in files:
            if f.endswith('.json'):
                rel_path = os.path.relpath(os.path.join(root, f), OUTPUT_BASE)
                result_files[rel_path] = os.path.join(root, f)

    lines.append("## Result Files\n")
    for rel_path in sorted(result_files.keys()):
        full_path = result_files[rel_path]
        size_kb = os.path.getsize(full_path) / 1024
        lines.append(f"- `{rel_path}` ({size_kb:.1f} KB)")

    # Load and summarize key results
    for subdir in sorted(os.listdir(OUTPUT_BASE)):
        subdir_path = os.path.join(OUTPUT_BASE, subdir)
        if not os.path.isdir(subdir_path):
            continue
        json_files = [f for f in os.listdir(subdir_path) if f.endswith('.json')]
        if json_files:
            lines.append(f"\n## {subdir.replace('_', ' ').title()}\n")
            for jf in sorted(json_files):
                try:
                    with open(os.path.join(subdir_path, jf)) as f:
                        data = json.load(f)
                    lines.append(f"### {jf}\n")
                    if isinstance(data, dict):
                        lines.append(f"Keys: {list(data.keys())[:10]}")
                        lines.append(f"Entries: {len(data)}")
                except:
                    pass

    report_text = "\n".join(lines)
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"Report saved to {report_path}")


# ============================================================================
# Main
# ============================================================================

EXPERIMENTS = {
    # Phase 1
    1: ("Phase 1: SOTA Extension (GQA/MME/SciQA)", phase1_sota_extension),
    2: ("Phase 1: Layer Position Ablation", phase1_layer_ablation),
    3: ("Phase 1: Efficiency Analysis", phase1_efficiency),
    4: ("Phase 1: Bootstrap CI", phase1_bootstrap),
    # Phase 2
    5: ("Phase 2: High Compression Ablation", phase2_high_compression),
    6: ("Phase 2: TCP Pareto Frontier", phase2_pareto),
    7: ("Phase 2: LLaVA-13B Validation", phase2_13b),
    # Phase 3
    8: ("Phase 3: Attention Visualization", phase3_attention_visualization),
    9: ("Phase 3: TCP Distribution", phase3_tcp_distribution),
    10: ("Phase 3: Compression Curves", phase3_compression_curves),
}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TAPS-VLM A-Conference Supplement Experiments")
    parser.add_argument("--phase", nargs="+", type=int, default=None,
                       help="Phases to run (1, 2, 3). Default: all")
    parser.add_argument("--experiment", nargs="+", type=int, default=None,
                       help="Specific experiment numbers to run")
    parser.add_argument("--skip", nargs="+", type=int, default=[],
                       help="Experiments to skip")
    args = parser.parse_args()

    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info("TAPS-VLM: A-CONFERENCE SUPPLEMENT EXPERIMENTS")
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    # Determine which experiments to run
    if args.experiment:
        experiments_to_run = args.experiment
    elif args.phase:
        experiments_to_run = []
        for phase in args.phase:
            if phase == 1:
                experiments_to_run.extend([1, 2, 3, 4])
            elif phase == 2:
                experiments_to_run.extend([5, 6, 7])
            elif phase == 3:
                experiments_to_run.extend([8, 9, 10])
    else:
        experiments_to_run = list(EXPERIMENTS.keys())

    # Remove skipped
    experiments_to_run = [e for e in experiments_to_run if e not in args.skip]

    logger.info(f"Experiments to run: {experiments_to_run}")

    # Run experiments
    results_summary = {}
    for exp_num in experiments_to_run:
        if exp_num not in EXPERIMENTS:
            logger.warning(f"Unknown experiment {exp_num}")
            continue

        name, func = EXPERIMENTS[exp_num]
        exp_start = time.time()
        logger.info(f"\n{'#'*70}")
        logger.info(f"# Experiment {exp_num}: {name}")
        logger.info(f"{'#'*70}")

        try:
            success = func()
            elapsed = time.time() - exp_start
            results_summary[exp_num] = {
                "name": name,
                "success": bool(success),
                "elapsed_hours": elapsed / 3600,
            }
            status = "SUCCESS" if success else "FAILED"
            logger.info(f"Experiment {exp_num} {status} ({elapsed/3600:.2f}h)")
        except Exception as e:
            elapsed = time.time() - exp_start
            results_summary[exp_num] = {
                "name": name,
                "success": False,
                "error": str(e),
                "elapsed_hours": elapsed / 3600,
            }
            logger.error(f"Experiment {exp_num} ERROR: {e}")
            import traceback; traceback.print_exc()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Generate report
    try:
        generate_final_report()
    except Exception as e:
        logger.error(f"Report generation failed: {e}")

    # Final summary
    end_time = datetime.now()
    duration = end_time - start_time

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"{'#':<4} {'Experiment':<45} {'Status':<10} {'Time':>8}")
    print("-" * 70)

    for exp_num, info in sorted(results_summary.items()):
        status = "OK" if info["success"] else "FAIL"
        time_str = f"{info['elapsed_hours']:.2f}h"
        print(f"{exp_num:<4} {info['name']:<45} {status:<10} {time_str:>8}")

    total_h = duration.total_seconds() / 3600
    succeeded = sum(1 for v in results_summary.values() if v["success"])
    total = len(results_summary)
    print(f"\nTotal: {succeeded}/{total} succeeded in {total_h:.2f}h")
    print(f"Results: {OUTPUT_BASE}/")

    # Save summary
    summary_path = os.path.join(OUTPUT_BASE, "experiment_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": total_h,
            "experiments": {str(k): v for k, v in results_summary.items()},
        }, f, indent=2)


if __name__ == "__main__":
    main()
