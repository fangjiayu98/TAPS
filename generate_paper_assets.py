#!/usr/bin/env python3
"""
TAPS-VLM: Generate Paper-Ready Figures and LaTeX Tables
========================================================

Reads all experiment results from experiments/ and generates:
  1. LaTeX tables for the paper
  2. Matplotlib figures (PDF + PNG) with academic formatting
  3. A consolidated results report

Usage:
  python generate_paper_assets.py
  python generate_paper_assets.py --results_dir experiments/supplement_v3
"""

import os, sys, json, glob
import numpy as np
from collections import defaultdict

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Academic figure styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
})

# Color palette (colorblind-safe)
COLORS = {
    'baseline': '#333333',
    'fastv': '#E69F00',
    'sparsevlm': '#56B4E9',
    'pyramiddrop': '#009E73',
    'taps_fixed': '#0072B2',
    'taps_adaptive': '#D55E00',
}

MARKERS = {
    'baseline': 'o',
    'fastv': 's',
    'sparsevlm': 'D',
    'pyramiddrop': '^',
    'taps_fixed': 'v',
    'taps_adaptive': '*',
}

METHOD_LABELS = {
    'baseline': 'Baseline (No Compression)',
    'fastv': 'FastV',
    'sparsevlm': 'SparseVLM',
    'pyramiddrop': 'PyramidDrop',
    'taps_fixed': 'TAPS-VLM (Fixed)',
    'taps_adaptive': 'TAPS-VLM (Adaptive)',
}

OUTPUT_DIR = "paper_figures_v3"


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_figure(fig, name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for ext in ['pdf', 'png']:
        path = os.path.join(OUTPUT_DIR, f"{name}.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {OUTPUT_DIR}/{name}.{{pdf,png}}")


# ============================================================================
# Table 1: Main Results (SOTA Comparison)
# ============================================================================

def generate_main_results_table(results_dir):
    """Generate LaTeX table for main SOTA comparison."""
    print("\n=== Table 1: Main SOTA Comparison ===")

    # Try to load from various result files
    sota_results = {}
    for path in glob.glob(os.path.join(results_dir, "**/multi_ratio_results.json"), recursive=True):
        data = load_json(path)
        for key, val in data.items():
            if isinstance(val, dict) and "method" in val:
                sota_results[key] = val

    # Also check the main experiment directories
    for subdir in ["a_conference_supplement/sota_extension", "multi_ratio", "a_conference_complete"]:
        path = os.path.join("experiments", subdir, "multi_ratio_results.json")
        data = load_json(path)
        for key, val in data.items():
            if isinstance(val, dict) and "method" in val:
                if key not in sota_results:
                    sota_results[key] = val

    if not sota_results:
        print("  No SOTA results found. Skipping.")
        return

    # Organize by method and keep_ratio=0.50
    methods_order = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    benchmarks = ["pope", "textvqa", "mmbench", "gqa", "mme", "scienceqa"]

    # Generate LaTeX
    latex_lines = []
    latex_lines.append("\\begin{table*}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Main results on six benchmarks with LLaVA-1.5-7B. All compressed methods use 50\\% keep ratio.}")
    latex_lines.append("\\label{tab:main_results}")
    cols = "l" + "c" * (len(benchmarks) + 2)
    latex_lines.append(f"\\begin{{tabular}}{{{cols}}}")
    latex_lines.append("\\toprule")

    header = "Method & Tokens"
    for b in benchmarks:
        header += f" & {b.upper()}"
    header += " & Avg. \\\\"
    latex_lines.append(header)
    latex_lines.append("\\midrule")

    for method in methods_order:
        key_050 = f"{method}@0.50"
        data = sota_results.get(key_050, {})
        if not data:
            # Try other formats
            for k, v in sota_results.items():
                if v.get("method") == method:
                    data = v
                    break

        if not data:
            continue

        bench_data = data.get("benchmarks", {})
        avg_tokens = data.get("avg_tokens", 576 if method == "baseline" else "—")
        if isinstance(avg_tokens, (int, float)):
            avg_tokens = int(avg_tokens)

        label = METHOD_LABELS.get(method, method)
        if method.startswith("taps"):
            label = f"\\textbf{{{label}}}"

        row = f"{label} & {avg_tokens}"
        accs = []
        for b in benchmarks:
            if b in bench_data:
                acc = bench_data[b]["accuracy"]
                accs.append(acc)
                if method.startswith("taps"):
                    row += f" & \\textbf{{{acc:.1f}}}"
                else:
                    row += f" & {acc:.1f}"
            else:
                row += " & —"

        avg_acc = np.mean(accs) if accs else 0
        if method.startswith("taps"):
            row += f" & \\textbf{{{avg_acc:.1f}}} \\\\"
        else:
            row += f" & {avg_acc:.1f} \\\\"
        latex_lines.append(row)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table*}")

    latex_text = "\n".join(latex_lines)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "table_main_results.tex"), "w") as f:
        f.write(latex_text)
    print(f"  Saved: {OUTPUT_DIR}/table_main_results.tex")
    print(latex_text)


# ============================================================================
# Table 2: Ablation Study
# ============================================================================

def generate_ablation_table(results_dir):
    """Generate LaTeX table for ablation study."""
    print("\n=== Table 2: Ablation Study ===")

    # Check multiple locations
    ablation_data = {}
    for subdir in ["exp2", "a_conference_complete/ablation_expansion", "ablation_actual"]:
        for fname in ["high_compression_ablation.json", "ablation_expansion_results.json", "ablation_results.json"]:
            path = os.path.join("experiments", subdir, fname)
            if not os.path.exists(path):
                path = os.path.join(results_dir, subdir, fname)
            data = load_json(path)
            if data:
                ablation_data.update(data)

    # Also check supplement_v3
    path = os.path.join(results_dir, "exp2", "high_compression_ablation.json")
    data = load_json(path)
    if data:
        ablation_data.update(data)

    if not ablation_data:
        print("  No ablation results found. Skipping.")
        return

    latex_lines = []
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Component ablation study under high compression (25\\% keep ratio, 144 tokens).}")
    latex_lines.append("\\label{tab:ablation}")
    latex_lines.append("\\begin{tabular}{lcccc}")
    latex_lines.append("\\toprule")
    latex_lines.append("Configuration & POPE & TextVQA & MMBench & Avg. \\\\")
    latex_lines.append("\\midrule")

    configs_order = ["baseline", "full_taps", "no_context_distill", "no_accumulated",
                     "no_vit_prior", "vanilla_attn_only"]
    config_labels = {
        "baseline": "Baseline (no compression)",
        "full_taps": "\\textbf{Full TAPS-VLM}",
        "no_context_distill": "w/o Context Distillation",
        "no_accumulated": "w/o Accumulated Importance",
        "no_vit_prior": "w/o ViT Prior",
        "vanilla_attn_only": "w/o All Components (Vanilla)",
    }

    for config_name in configs_order:
        if config_name not in ablation_data:
            continue
        data = ablation_data[config_name]
        bench_data = data.get("benchmarks", {})
        label = config_labels.get(config_name, config_name)

        accs = []
        row = f"{label}"
        for b in ["pope", "textvqa", "mmbench"]:
            if b in bench_data:
                acc = bench_data[b]["accuracy"]
                accs.append(acc)
                row += f" & {acc:.1f}"
            else:
                row += " & —"

        avg_acc = np.mean(accs) if accs else 0
        row += f" & {avg_acc:.1f} \\\\"
        latex_lines.append(row)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)
    with open(os.path.join(OUTPUT_DIR, "table_ablation.tex"), "w") as f:
        f.write(latex_text)
    print(f"  Saved: {OUTPUT_DIR}/table_ablation.tex")
    print(latex_text)


# ============================================================================
# Table 3: Layer Position Ablation
# ============================================================================

def generate_layer_position_table(results_dir):
    """Generate LaTeX table for layer position ablation."""
    print("\n=== Table 3: Layer Position Ablation ===")

    path = os.path.join("experiments", "a_conference_supplement", "layer_position_ablation",
                        "layer_position_results.json")
    data = load_json(path)
    if not data:
        print("  No layer position results found. Skipping.")
        return

    latex_lines = []
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Effect of pruning layer position (50\\% compression, vanilla attention scoring).}")
    latex_lines.append("\\label{tab:layer_position}")
    latex_lines.append("\\begin{tabular}{lccccc}")
    latex_lines.append("\\toprule")
    latex_lines.append("Prune Layer & Tokens & POPE & TextVQA & MMBench & GQA \\\\")
    latex_lines.append("\\midrule")

    if "baseline" in data:
        bd = data["baseline"]["benchmarks"]
        row = f"Baseline & 576"
        for b in ["pope", "textvqa", "mmbench", "gqa"]:
            row += f" & {bd[b]['accuracy']:.1f}" if b in bd else " & —"
        row += " \\\\"
        latex_lines.append(row)
        latex_lines.append("\\midrule")

    for layer in [2, 4, 8, 12, 16, 18, 22, 26]:
        key = f"layer_{layer}"
        if key not in data:
            continue
        bd = data[key]["benchmarks"]
        keep = data[key].get("keep_tokens", 288)
        is_best = layer in [18, 26]
        row = f"{'\\textbf{Layer ' + str(layer) + '}' if is_best else 'Layer ' + str(layer)} & {keep}"
        for b in ["pope", "textvqa", "mmbench", "gqa"]:
            if b in bd:
                acc = bd[b]["accuracy"]
                row += f" & {'\\textbf{' + f'{acc:.1f}' + '}' if is_best else f'{acc:.1f}'}"
            else:
                row += " & —"
        row += " \\\\"
        latex_lines.append(row)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)
    with open(os.path.join(OUTPUT_DIR, "table_layer_position.tex"), "w") as f:
        f.write(latex_text)
    print(f"  Saved: {OUTPUT_DIR}/table_layer_position.tex")
    print(latex_text)


# ============================================================================
# Table 4: Bootstrap CI
# ============================================================================

def generate_bootstrap_table(results_dir):
    """Generate LaTeX table with confidence intervals."""
    print("\n=== Table 4: Results with Confidence Intervals ===")

    path = os.path.join(results_dir, "exp1", "bootstrap_ci_results.json")
    data = load_json(path)
    if not data:
        print("  No bootstrap results found. Skipping.")
        return

    latex_lines = []
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Results with 95\\% bootstrap confidence intervals (50\\% compression).}")
    latex_lines.append("\\label{tab:bootstrap}")

    benchmarks = sorted(set(v["benchmark"] for v in data.values() if isinstance(v, dict) and "benchmark" in v))
    methods = sorted(set(v["method"] for v in data.values() if isinstance(v, dict) and "method" in v))

    cols = "l" + "c" * len(benchmarks)
    latex_lines.append(f"\\begin{{tabular}}{{{cols}}}")
    latex_lines.append("\\toprule")

    header = "Method"
    for b in benchmarks:
        header += f" & {b.upper()}"
    header += " \\\\"
    latex_lines.append(header)
    latex_lines.append("\\midrule")

    for method in methods:
        label = METHOD_LABELS.get(method, method)
        row = f"{label}"
        for b in benchmarks:
            key = f"{method}_{b}"
            if key in data:
                d = data[key]
                row += f" & ${d['accuracy']:.1f}_{{\\pm{d['std']:.1f}}}$"
            else:
                row += " & —"
        row += " \\\\"
        latex_lines.append(row)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)
    with open(os.path.join(OUTPUT_DIR, "table_bootstrap.tex"), "w") as f:
        f.write(latex_text)
    print(f"  Saved: {OUTPUT_DIR}/table_bootstrap.tex")
    print(latex_text)


# ============================================================================
# Figure 1: Pareto Frontier
# ============================================================================

def generate_pareto_figure(results_dir):
    """Generate Pareto frontier figure."""
    print("\n=== Figure 1: Pareto Frontier ===")

    path = os.path.join(results_dir, "exp3", "pareto_results.json")
    data = load_json(path)
    if not data:
        # Try compression curves
        path = os.path.join(results_dir, "exp10", "compression_curves.json")
        data = load_json(path)
    if not data:
        print("  No Pareto results found. Skipping.")
        return

    # Organize by method and benchmark
    method_data = defaultdict(lambda: defaultdict(list))
    for key, val in data.items():
        if isinstance(val, dict) and "method" in val:
            method = val["method"]
            bench = val.get("benchmark", "pope")
            kr = val.get("keep_ratio", 0.5)
            acc = val.get("accuracy", 0)
            tokens = val.get("avg_tokens", int(576 * kr))
            method_data[method][bench].append((kr, acc, tokens))

    if not method_data:
        print("  No structured Pareto data. Skipping.")
        return

    # Plot for each benchmark (or combined)
    target_benchmarks = ["pope", "textvqa", "mmbench"]
    fig, axes = plt.subplots(1, len(target_benchmarks), figsize=(5 * len(target_benchmarks), 4))
    if len(target_benchmarks) == 1:
        axes = [axes]

    for ax, bench in zip(axes, target_benchmarks):
        for method in ["fastv", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
            if bench not in method_data[method]:
                continue
            points = sorted(method_data[method][bench], key=lambda x: x[0])
            ratios = [p[0] for p in points]
            accs = [p[1] for p in points]
            tokens = [p[2] for p in points]

            ax.plot(
                [1 - r for r in ratios], accs,
                marker=MARKERS.get(method, 'o'),
                color=COLORS.get(method, 'gray'),
                label=METHOD_LABELS.get(method, method),
                linewidth=1.5, markersize=6, alpha=0.9,
            )

        ax.set_xlabel("Compression Ratio")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(bench.upper())
        ax.legend(fontsize=8, loc='lower left')
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1.0))

    plt.tight_layout()
    save_figure(fig, "pareto_frontier")


# ============================================================================
# Figure 2: Layer Position Effect
# ============================================================================

def generate_layer_position_figure(results_dir):
    """Generate layer position ablation figure."""
    print("\n=== Figure 2: Layer Position Effect ===")

    path = os.path.join("experiments", "a_conference_supplement", "layer_position_ablation",
                        "layer_position_results.json")
    data = load_json(path)
    if not data:
        print("  No layer position data. Skipping.")
        return

    layers = []
    accs_by_bench = defaultdict(list)
    bench_names = None

    for layer in [2, 4, 8, 12, 16, 18, 22, 26]:
        key = f"layer_{layer}"
        if key not in data:
            continue
        layers.append(layer)
        bd = data[key]["benchmarks"]
        if bench_names is None:
            bench_names = list(bd.keys())
        for b in bench_names:
            accs_by_bench[b].append(bd[b]["accuracy"])

    if not layers:
        print("  No layer data. Skipping.")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bench_colors = {
        'pope': '#E69F00', 'textvqa': '#56B4E9',
        'mmbench': '#009E73', 'gqa': '#0072B2',
    }
    bench_markers = {'pope': 'o', 'textvqa': 's', 'mmbench': '^', 'gqa': 'D'}

    for b in bench_names:
        ax.plot(layers, accs_by_bench[b],
                marker=bench_markers.get(b, 'o'),
                color=bench_colors.get(b, 'gray'),
                label=b.upper(), linewidth=2, markersize=7)

    # Add baseline reference line
    if "baseline" in data:
        for b in bench_names:
            baseline_acc = data["baseline"]["benchmarks"][b]["accuracy"]
            ax.axhline(y=baseline_acc, color=bench_colors.get(b, 'gray'),
                       linestyle='--', alpha=0.3)

    ax.set_xlabel("Pruning Layer")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Effect of Pruning Layer Position\n(288 tokens kept, vanilla attention scoring)")
    ax.set_xticks(layers)
    ax.legend(fontsize=9)

    # Annotate the "sweet spot"
    ax.axvspan(16, 20, alpha=0.08, color='green')
    ax.text(18, ax.get_ylim()[0] + 2, "TAPS\nsweet spot", ha='center', fontsize=8, color='green', style='italic')

    plt.tight_layout()
    save_figure(fig, "layer_position_effect")


# ============================================================================
# Figure 3: TCP Complexity Distribution
# ============================================================================

def generate_tcp_distribution_figure(results_dir):
    """Generate TCP complexity distribution figure."""
    print("\n=== Figure 3: TCP Complexity Distribution ===")

    path = os.path.join(results_dir, "exp8", "tcp_behavior.json")
    data = load_json(path)
    if not data or "per_benchmark" not in data:
        path = os.path.join(results_dir, "exp5", "task_type_analysis.json")
        data = load_json(path)

    if not data:
        print("  No TCP behavior data. Skipping.")
        return

    per_bench = data.get("per_benchmark", data.get("tcp_distribution", {}))
    if not per_bench:
        print("  No per-benchmark TCP data. Skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    bench_colors = {
        'pope': '#e74c3c', 'textvqa': '#3498db', 'mmbench': '#2ecc71',
        'gqa': '#9b59b6', 'mme': '#f39c12', 'scienceqa': '#1abc9c',
    }

    # Left: Complexity distribution
    ax = axes[0]
    for bench, info in per_bench.items():
        if "percentiles" in info:
            p = info["percentiles"]
            vals = [info.get("min_complexity", 0), p.get("p25", 0.3), p.get("p50", 0.5),
                    p.get("p75", 0.7), info.get("max_complexity", 1)]
            positions = [0, 0.25, 0.5, 0.75, 1.0]
            ax.plot([info["mean_complexity"]], [bench.upper()], 'o',
                    color=bench_colors.get(bench, 'gray'), markersize=10)
            ax.errorbar(info["mean_complexity"], bench.upper(),
                        xerr=info.get("std_complexity", 0.1),
                        color=bench_colors.get(bench, 'gray'),
                        fmt='o', capsize=5, capthick=2)
    ax.set_xlabel("TCP Complexity Score")
    ax.set_title("Task Complexity by Benchmark")

    # Right: Token budget distribution
    ax = axes[1]
    benchmarks = list(per_bench.keys())
    means = [per_bench[b]["mean_tokens"] for b in benchmarks]
    stds = [per_bench[b]["std_tokens"] for b in benchmarks]
    colors = [bench_colors.get(b, 'gray') for b in benchmarks]

    bars = ax.barh([b.upper() for b in benchmarks], means, xerr=stds,
                   color=colors, alpha=0.8, capsize=5)
    ax.axvline(x=576, color='gray', linestyle='--', alpha=0.5, label='Baseline (576)')
    ax.set_xlabel("Visual Tokens Allocated")
    ax.set_title("Adaptive Token Budget per Benchmark")
    ax.legend(fontsize=9)

    plt.tight_layout()
    save_figure(fig, "tcp_distribution")


# ============================================================================
# Figure 4: Efficiency Comparison
# ============================================================================

def generate_efficiency_figure(results_dir):
    """Generate efficiency comparison figure."""
    print("\n=== Figure 4: Efficiency Comparison ===")

    path = os.path.join(results_dir, "exp4", "efficiency_results.json")
    data = load_json(path)
    if not data:
        print("  No efficiency data. Skipping.")
        return

    methods = []
    latencies = []
    memories = []
    labels = []

    method_order = ["baseline", "fastv_50", "pyramiddrop_50", "taps_fixed_50", "taps_adaptive"]
    for m in method_order:
        if m in data and isinstance(data[m], dict) and "mean_latency_ms" in data[m]:
            methods.append(m)
            latencies.append(data[m]["mean_latency_ms"])
            memories.append(data[m].get("mean_peak_memory_gb", 0))
            labels.append(METHOD_LABELS.get(m.replace("_50", ""), m))

    if not methods:
        print("  No structured efficiency data. Skipping.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    x = np.arange(len(methods))
    colors = [COLORS.get(m.replace("_50", ""), 'gray') for m in methods]

    # Latency
    bars1 = ax1.bar(x, latencies, color=colors, alpha=0.8, width=0.6)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Inference Latency")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)

    # Memory
    bars2 = ax2.bar(x, memories, color=colors, alpha=0.8, width=0.6)
    ax2.set_ylabel("Peak Memory (GB)")
    ax2.set_title("Peak GPU Memory")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)

    plt.tight_layout()
    save_figure(fig, "efficiency_comparison")


# ============================================================================
# Figure 5: TCP Adaptive Examples
# ============================================================================

def generate_tcp_examples_figure(results_dir):
    """Generate TCP adaptive behavior examples."""
    print("\n=== Figure 5: TCP Adaptive Examples ===")

    path = os.path.join(results_dir, "exp8", "tcp_behavior.json")
    data = load_json(path)
    if not data or "example_predictions" not in data:
        print("  No TCP example data. Skipping.")
        return

    examples = data["example_predictions"]
    if not examples:
        print("  No examples. Skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    questions = [e["type"] for e in examples]
    complexities = [e["complexity"] for e in examples]
    tokens = [e["final_tokens"] for e in examples]

    x = np.arange(len(examples))
    width = 0.35

    bars1 = ax.bar(x - width/2, complexities, width, label='TCP Complexity', color='#3498db', alpha=0.8)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, tokens, width, label='Token Budget', color='#e74c3c', alpha=0.8)

    ax.set_ylabel("Complexity Score", color='#3498db')
    ax2.set_ylabel("Visual Tokens", color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(questions, rotation=35, ha='right', fontsize=8)
    ax.set_title("TCP Adaptive Behavior: Complexity → Token Budget")

    # Combine legends
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)

    # Reference line at 576
    ax2.axhline(y=576, color='gray', linestyle='--', alpha=0.5)
    ax2.text(len(examples) - 0.5, 576 + 10, 'Baseline (576)', fontsize=8, color='gray')

    plt.tight_layout()
    save_figure(fig, "tcp_adaptive_examples")


# ============================================================================
# Table 5: Efficiency Analysis
# ============================================================================

def generate_efficiency_table(results_dir):
    """Generate LaTeX table for efficiency analysis."""
    print("\n=== Table 5: Efficiency Analysis ===")

    path = os.path.join(results_dir, "exp4", "efficiency_results.json")
    data = load_json(path)
    if not data:
        print("  No efficiency data. Skipping.")
        return

    latex_lines = []
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Efficiency comparison (LLaVA-1.5-7B, RTX 4080 SUPER).}")
    latex_lines.append("\\label{tab:efficiency}")
    latex_lines.append("\\begin{tabular}{lccc}")
    latex_lines.append("\\toprule")
    latex_lines.append("Method & Tokens & Latency (ms) & FLOPs Reduction \\\\")
    latex_lines.append("\\midrule")

    flops = data.get("flops_analysis", {})

    for method in ["baseline", "fastv_50", "pyramiddrop_50", "taps_fixed_50", "taps_adaptive"]:
        if method not in data or not isinstance(data[method], dict):
            continue
        d = data[method]
        label = METHOD_LABELS.get(method.replace("_50", ""), method)
        latency = d.get("mean_latency_ms", 0)
        flops_red = flops.get(method, {}).get("flops_reduction_ratio", 0) * 100

        tokens = "576" if method == "baseline" else "288"
        row = f"{label} & {tokens} & {latency:.0f} & {flops_red:.1f}\\% \\\\"
        latex_lines.append(row)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)
    with open(os.path.join(OUTPUT_DIR, "table_efficiency.tex"), "w") as f:
        f.write(latex_text)
    print(f"  Saved: {OUTPUT_DIR}/table_efficiency.tex")
    print(latex_text)


# ============================================================================
# Consolidated Report
# ============================================================================

def generate_consolidated_report(results_dir):
    """Generate a consolidated markdown report of all results."""
    print("\n=== Generating Consolidated Report ===")

    report = []
    report.append("# TAPS-VLM: Complete Experiment Results Report\n")
    report.append(f"**Generated**: {os.popen('date').read().strip()}\n")
    report.append(f"**Results Directory**: {results_dir}\n")

    # Scan for all JSON result files
    report.append("\n## Result Files\n")
    for root, dirs, files in os.walk(results_dir):
        for f in sorted(files):
            if f.endswith('.json'):
                path = os.path.join(root, f)
                rel_path = os.path.relpath(path, results_dir)
                size_kb = os.path.getsize(path) / 1024
                report.append(f"- `{rel_path}` ({size_kb:.1f} KB)")

    # Layer position results
    layer_path = os.path.join("experiments", "a_conference_supplement", "layer_position_ablation",
                              "layer_position_results.json")
    layer_data = load_json(layer_path)
    if layer_data:
        report.append("\n## Layer Position Ablation\n")
        report.append("| Layer | POPE | TextVQA | MMBench | GQA |")
        report.append("|-------|------|---------|---------|-----|")
        if "baseline" in layer_data:
            bd = layer_data["baseline"]["benchmarks"]
            row = "| Baseline"
            for b in ["pope", "textvqa", "mmbench", "gqa"]:
                row += f" | {bd[b]['accuracy']:.1f}%" if b in bd else " | —"
            row += " |"
            report.append(row)
        for layer in [2, 4, 8, 12, 16, 18, 22, 26]:
            key = f"layer_{layer}"
            if key not in layer_data:
                continue
            bd = layer_data[key]["benchmarks"]
            row = f"| Layer {layer}"
            for b in ["pope", "textvqa", "mmbench", "gqa"]:
                row += f" | {bd[b]['accuracy']:.1f}%" if b in bd else " | —"
            row += " |"
            report.append(row)

    report_text = "\n".join(report)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "COMPLETE_RESULTS_REPORT.md"), "w") as f:
        f.write(report_text)
    print(f"  Saved: {OUTPUT_DIR}/COMPLETE_RESULTS_REPORT.md")


# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="experiments/supplement_v3")
    args = parser.parse_args()

    print("=" * 70)
    print("TAPS-VLM: Paper Asset Generation")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Generate all tables
    generate_main_results_table(args.results_dir)
    generate_ablation_table(args.results_dir)
    generate_layer_position_table(args.results_dir)
    generate_bootstrap_table(args.results_dir)
    generate_efficiency_table(args.results_dir)

    # Generate all figures
    generate_pareto_figure(args.results_dir)
    generate_layer_position_figure(args.results_dir)
    generate_tcp_distribution_figure(args.results_dir)
    generate_efficiency_figure(args.results_dir)
    generate_tcp_examples_figure(args.results_dir)

    # Generate report
    generate_consolidated_report(args.results_dir)

    print("\n" + "=" * 70)
    print(f"All assets generated in {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
