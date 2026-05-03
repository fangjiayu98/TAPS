#!/usr/bin/env python3
"""
Generate analysis figures from existing experiment data.
Produces figures for:
1. Layer position analysis (early vs late pruning impact)
2. TCP complexity → token allocation
3. Per-benchmark breakdown
"""

import os, json
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not available, generating data summaries only")

BASE = "/root/autodl-tmp/0205llm/TAPS-VLM/experiments"
OUT_DIR = "/root/autodl-tmp/0205llm/TAPS-VLM/paper_figures_v2"
os.makedirs(OUT_DIR, exist_ok=True)


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def fig1_layer_position_analysis():
    """Bar chart: accuracy by method, grouped by pruning timing."""
    data = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    if not data:
        return

    methods = {
        "Baseline\n(no pruning)": ("baseline@0.50", "#2ecc71"),
        "FastV\n(L2)": ("fastv@0.50", "#e74c3c"),
        "SparseVLM\n(L2,6,15)": ("sparsevlm@0.50", "#e67e22"),
        "PyramidDrop\n(L8,16,24)": ("pyramiddrop@0.50", "#3498db"),
        "TAPS-fixed\n(L18,26)": ("taps_fixed@0.50", "#9b59b6"),
        "TAPS-adapt.\n(L18,26+TCP)": ("taps_adaptive@0.50", "#1abc9c"),
    }

    if not HAS_MPL:
        print("\nFig 1: Layer Position Analysis")
        for label, (key, _) in methods.items():
            if key in data:
                print(f"  {label.replace(chr(10),' ')}: {data[key]['avg_accuracy']:.1f}%")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    x = np.arange(len(methods))
    width = 0.6

    labels = list(methods.keys())
    accs = []
    colors = []
    for label, (key, color) in methods.items():
        if key in data:
            accs.append(data[key]["avg_accuracy"])
        else:
            accs.append(0)
        colors.append(color)

    bars = ax.bar(x, accs, width, color=colors, edgecolor='white', linewidth=0.5)

    # Add value labels
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Impact of Pruning Layer Position (50% Keep Ratio)", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 80)
    ax.axhline(y=data["baseline@0.50"]["avg_accuracy"], color='gray', linestyle='--',
               alpha=0.5, label='Baseline')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add annotation for the "pruning timing matters" finding
    ax.annotate("Early pruning\n(catastrophic)", xy=(1, 37), xytext=(1, 50),
                fontsize=9, color='red', ha='center',
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax.annotate("Late pruning\n(near-lossless)", xy=(4, 70), xytext=(4, 60),
                fontsize=9, color='green', ha='center',
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5))

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig1_layer_position.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig1_layer_position.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig1_layer_position.pdf/png")


def fig2_tcp_analysis():
    """Visualization of TCP's task-aware token allocation."""
    import sys
    sys.path.insert(0, "/root/autodl-tmp/0205llm/TAPS-VLM")
    sys.path.insert(0, "/root/autodl-tmp/0205llm/TAPS-VLM/src")
    from src.models.llava_taps_integration import keyword_predict_complexity, complexity_to_schedule

    # TCP complexity range
    complexities = np.linspace(0, 1, 100)
    final_tokens = [min(complexity_to_schedule(c, 576).values()) for c in complexities]
    stage1_tokens = [complexity_to_schedule(c, 576).get(18, 576) for c in complexities]

    # Benchmark examples
    benchmark_examples = {
        "POPE\n(Yes/No)": 0.15,
        "TextVQA\n(OCR)": 0.85,
        "MMBench\n(Multi-choice)": 0.80,
    }

    if not HAS_MPL:
        print("\nFig 2: TCP Analysis")
        print(f"  Complexity range: 0.0→{final_tokens[0]} tokens, 1.0→{final_tokens[-1]} tokens")
        for name, c in benchmark_examples.items():
            tokens = min(complexity_to_schedule(c, 576).values())
            print(f"  {name.replace(chr(10),' ')}: complexity={c:.2f}, tokens={tokens}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Complexity → Token allocation curve
    ax1.fill_between(complexities, final_tokens, stage1_tokens, alpha=0.3, color='#3498db',
                     label='Stage 1 tokens (L18)')
    ax1.fill_between(complexities, 0, final_tokens, alpha=0.3, color='#e74c3c',
                     label='Final tokens (L26)')
    ax1.plot(complexities, stage1_tokens, color='#3498db', linewidth=2)
    ax1.plot(complexities, final_tokens, color='#e74c3c', linewidth=2)

    # Mark benchmark positions
    colors = ['#2ecc71', '#e67e22', '#9b59b6']
    for (name, c), color in zip(benchmark_examples.items(), colors):
        tokens = min(complexity_to_schedule(c, 576).values())
        ax1.scatter([c], [tokens], s=100, color=color, zorder=5, edgecolors='black')
        ax1.annotate(name, xy=(c, tokens), xytext=(c-0.08, tokens-60),
                    fontsize=9, ha='center')

    ax1.set_xlabel("Task Complexity (TCP output)", fontsize=11)
    ax1.set_ylabel("Visual Tokens Kept", fontsize=11)
    ax1.set_title("TCP Adaptive Token Allocation", fontsize=13)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(0, 600)
    ax1.axhline(y=576, color='gray', linestyle='--', alpha=0.5, label='Full tokens (576)')
    ax1.legend(fontsize=9)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right: Per-benchmark token distribution comparison
    data = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    if data:
        benchmarks = ["pope", "textvqa", "mmbench"]
        bench_labels = ["POPE", "TextVQA", "MMBench"]

        x = np.arange(len(benchmarks))
        width = 0.25

        # Baseline tokens
        bl_tokens = [576] * 3

        # Fixed method tokens (all 288)
        fixed_tokens = [288] * 3

        # TAPS-adaptive per-benchmark tokens (from TCP analysis)
        adaptive_tokens = [201, 472, 452]

        bars1 = ax2.bar(x - width, bl_tokens, width, label='Baseline (576)',
                       color='#bdc3c7', edgecolor='white')
        bars2 = ax2.bar(x, fixed_tokens, width, label='Fixed pruning (288)',
                       color='#3498db', edgecolor='white')
        bars3 = ax2.bar(x + width, adaptive_tokens, width, label='TAPS-adaptive',
                       color='#e74c3c', edgecolor='white')

        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                        f"{int(bar.get_height())}", ha='center', va='bottom', fontsize=9)

        ax2.set_ylabel("Visual Tokens", fontsize=11)
        ax2.set_title("Per-Benchmark Token Allocation", fontsize=13)
        ax2.set_xticks(x)
        ax2.set_xticklabels(bench_labels, fontsize=11)
        ax2.legend(fontsize=9)
        ax2.set_ylim(0, 650)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig2_tcp_analysis.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig2_tcp_analysis.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig2_tcp_analysis.pdf/png")


def fig3_per_benchmark():
    """Grouped bar chart: per-benchmark accuracy comparison."""
    data = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    if not data:
        return

    benchmarks = ["pope", "textvqa", "mmbench"]
    bench_labels = ["POPE", "TextVQA", "MMBench"]
    methods = ["baseline", "fastv", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    method_labels = ["Baseline", "FastV (L2)", "PyramidDrop", "TAPS-fixed", "TAPS-adaptive"]
    colors = ["#95a5a6", "#e74c3c", "#3498db", "#9b59b6", "#1abc9c"]

    if not HAS_MPL:
        print("\nFig 3: Per-benchmark Comparison")
        for bench, bl in zip(benchmarks, bench_labels):
            print(f"\n  {bl}:")
            for m, ml in zip(methods, method_labels):
                key = f"{m}@0.50"
                if key in data:
                    acc = data[key]["benchmarks"].get(bench, {}).get("accuracy", 0)
                    print(f"    {ml}: {acc:.1f}%")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)

    x = np.arange(len(methods))
    width = 0.6

    for idx, (bench, bl) in enumerate(zip(benchmarks, bench_labels)):
        ax = axes[idx]
        accs = []
        for m in methods:
            key = f"{m}@0.50"
            acc = data[key]["benchmarks"].get(bench, {}).get("accuracy", 0) if key in data else 0
            accs.append(acc)

        bars = ax.bar(x, accs, width, color=colors, edgecolor='white', linewidth=0.5)

        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{acc:.1f}", ha='center', va='bottom', fontsize=8)

        ax.set_title(bl, fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=8, rotation=30, ha='right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 0:
            ax.set_ylabel("Accuracy (%)", fontsize=11)

    plt.suptitle("Accuracy Comparison by Benchmark (50% Keep Ratio)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig3_per_benchmark.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig3_per_benchmark.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig3_per_benchmark.pdf/png")


def fig4_efficiency():
    """Efficiency scatter: accuracy vs latency/FLOPs."""
    prior = load_json(f"{BASE}/full_eval_final/full_results.json")
    if not prior:
        return

    eff = prior.get("efficiency", {})
    if not eff:
        return

    bl = eff.get("baseline", {})
    taps = eff.get("taps_vlm", {})

    if not HAS_MPL:
        print("\nFig 4: Efficiency")
        print(f"  Baseline: {bl.get('latency',{}).get('mean_ms',0):.0f}ms, "
              f"{bl.get('flops',{}).get('total_gflops',0):.0f} GFLOPs")
        print(f"  TAPS: {taps.get('latency',{}).get('mean_ms',0):.0f}ms, "
              f"{taps.get('flops',{}).get('total_gflops',0):.0f} GFLOPs")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Latency comparison bar chart
    methods_lat = ["Baseline", "TAPS-VLM"]
    latencies = [bl["latency"]["mean_ms"], taps["latency"]["mean_ms"]]
    lat_colors = ["#95a5a6", "#1abc9c"]

    bars = ax1.bar(methods_lat, latencies, color=lat_colors, edgecolor='white', width=0.5)
    for bar, lat in zip(bars, latencies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{lat:.0f}ms", ha='center', va='bottom', fontsize=11, fontweight='bold')

    speedup = latencies[0] / latencies[1]
    ax1.text(0.5, max(latencies) * 0.7, f"{speedup:.2f}x\nspeedup",
             ha='center', fontsize=14, fontweight='bold', color='#1abc9c',
             transform=ax1.get_xaxis_transform())

    ax1.set_ylabel("Inference Latency (ms)", fontsize=11)
    ax1.set_title("Inference Latency", fontsize=13)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # FLOPs comparison (stacked: attention vs MLP)
    methods_f = ["Baseline", "TAPS-VLM"]
    attn_flops = [bl["flops"]["attn_gflops"], taps["flops"]["attn_gflops"]]
    mlp_flops = [bl["flops"]["mlp_gflops"], taps["flops"]["mlp_gflops"]]

    bars1 = ax2.bar(methods_f, mlp_flops, color=["#bdc3c7", "#82e0aa"], edgecolor='white',
                    width=0.5, label='MLP FLOPs')
    bars2 = ax2.bar(methods_f, attn_flops, bottom=mlp_flops,
                    color=["#95a5a6", "#1abc9c"], edgecolor='white',
                    width=0.5, label='Attention FLOPs')

    total_bl = bl["flops"]["total_gflops"]
    total_taps = taps["flops"]["total_gflops"]
    red_pct = (1 - total_taps / total_bl) * 100
    ax2.text(1, total_taps + 100, f"{total_taps:.0f}\nGFLOPs\n({red_pct:.0f}% ↓)",
             ha='center', fontsize=10, fontweight='bold', color='#1abc9c')
    ax2.text(0, total_bl + 100, f"{total_bl:.0f}\nGFLOPs",
             ha='center', fontsize=10, color='gray')

    ax2.set_ylabel("GFLOPs", fontsize=11)
    ax2.set_title("Computational Cost", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig4_efficiency.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig4_efficiency.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig4_efficiency.pdf/png")


def fig5_pyramiddrop_degeneration():
    """PyramidDrop schedule degeneration analysis."""
    bc = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    cc = load_json(f"{BASE}/corrected_comparison/corrected_comparison.json")
    if not bc or not cc:
        print("Skipping fig5: missing data")
        return

    variants = {
        "Baseline\n(no prune)": (bc.get("baseline@0.50", {}), "#2ecc71"),
        "Corrected\nPyramidDrop\n(L8→L16→L24)": (cc.get("pyramiddrop@0.50", {}), "#e74c3c"),
        "Degenerate\nPyramidDrop\n(L24 only)": (bc.get("pyramiddrop@0.50", {}), "#e67e22"),
        "L24\nSingle-shot": (cc.get("late_single_l24@0.50", {}), "#3498db"),
        "TAPS-fixed\n(L18→L26)": (bc.get("taps_fixed@0.50", {}), "#9b59b6"),
        "TAPS-adapt.\n(TCP)": (bc.get("taps_adaptive@0.50", {}), "#1abc9c"),
    }

    if not HAS_MPL:
        print("\nFig 5: PyramidDrop Degeneration")
        for label, (d, _) in variants.items():
            if d:
                print(f"  {label.replace(chr(10),' ')}: {d.get('avg_accuracy', 0):.1f}%")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Overall accuracy bar chart
    ax = axes[0]
    labels = list(variants.keys())
    accs = [d.get("avg_accuracy", 0) if d else 0 for d, _ in variants.values()]
    colors = [c for _, c in variants.values()]

    bars = ax.bar(range(len(labels)), accs, color=colors, edgecolor='white', width=0.65)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Average Accuracy (%)", fontsize=11)
    ax.set_title("PyramidDrop Degeneration at 50% Keep Ratio", fontsize=12)
    ax.set_ylim(0, 80)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add annotation arrow showing the degeneration gap
    ax.annotate("", xy=(1, 56.4), xytext=(2, 70.5),
                arrowprops=dict(arrowstyle='<->', color='red', lw=2))
    ax.text(1.5, 63, "14.1%\ngap!", ha='center', fontsize=10, color='red', fontweight='bold')

    # Right: Per-benchmark breakdown for corrected vs degenerate
    ax2 = axes[1]
    benchmarks = ["pope", "textvqa", "mmbench"]
    bench_labels = ["POPE", "TextVQA", "MMBench"]
    x = np.arange(len(benchmarks))
    width = 0.18

    plot_methods = [
        ("Corrected PD", cc.get("pyramiddrop@0.50", {}), "#e74c3c"),
        ("Degenerate PD", bc.get("pyramiddrop@0.50", {}), "#e67e22"),
        ("L24 Single", cc.get("late_single_l24@0.50", {}), "#3498db"),
        ("TAPS-adaptive", bc.get("taps_adaptive@0.50", {}), "#1abc9c"),
    ]

    for i, (label, d, color) in enumerate(plot_methods):
        accs_b = [d.get("benchmarks", {}).get(b, {}).get("accuracy", 0) for b in benchmarks] if d else [0]*3
        bars = ax2.bar(x + i * width - 1.5 * width, accs_b, width, label=label, color=color, edgecolor='white')
        for bar, acc in zip(bars, accs_b):
            if acc > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f"{acc:.0f}", ha='center', va='bottom', fontsize=7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(bench_labels, fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.set_title("Per-Benchmark: Corrected vs Degenerate", fontsize=12)
    ax2.legend(fontsize=8, loc='lower right')
    ax2.set_ylim(0, 95)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig5_pyramiddrop_degeneration.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig5_pyramiddrop_degeneration.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig5_pyramiddrop_degeneration.pdf/png")


def fig6_multi_ratio():
    """Multi-ratio comparison chart (when data available)."""
    data = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")
    if not data:
        print("Skipping fig6: no multi-ratio data")
        return

    methods = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    method_labels = ["Baseline", "FastV", "SparseVLM", "PyramidDrop", "TAPS-fixed", "TAPS-adaptive"]
    colors = ["#95a5a6", "#e74c3c", "#e67e22", "#3498db", "#9b59b6", "#1abc9c"]
    markers = ["s", "v", "^", "D", "o", "*"]
    ratios = [0.35, 0.50, 0.65]

    if not HAS_MPL:
        print("\nFig 6: Multi-ratio Comparison")
        for m, ml in zip(methods, method_labels):
            vals = []
            for r in ratios:
                k = f"{m}@{r:.2f}"
                if k in data:
                    vals.append(f"{data[k]['avg_accuracy']:.1f}%")
                else:
                    vals.append("N/A")
            print(f"  {ml}: {' / '.join(vals)}")
        return

    fig, ax = plt.subplots(1, 1, figsize=(9, 6))

    for m, ml, color, marker in zip(methods, method_labels, colors, markers):
        xs, ys = [], []
        for r in ratios:
            k = f"{m}@{r:.2f}"
            if k in data:
                tok = int(576 * r)
                xs.append(tok)
                ys.append(data[k]["avg_accuracy"])

        if xs:
            linestyle = '--' if m == 'baseline' else '-'
            ms = 12 if m == 'taps_adaptive' else 8
            ax.plot(xs, ys, color=color, marker=marker, markersize=ms,
                    linewidth=2, linestyle=linestyle, label=ml)

    ax.set_xlabel("Target Visual Tokens", fontsize=12)
    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs Token Budget Across Methods", fontsize=14)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim(30, 75)
    ax.set_xticks([201, 288, 374, 576])
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig6_multi_ratio.pdf", bbox_inches='tight', dpi=300)
    plt.savefig(f"{OUT_DIR}/fig6_multi_ratio.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("Saved fig6_multi_ratio.pdf/png")


if __name__ == "__main__":
    fig1_layer_position_analysis()
    fig2_tcp_analysis()
    fig3_per_benchmark()
    fig4_efficiency()
    fig5_pyramiddrop_degeneration()
    fig6_multi_ratio()
    print(f"\nAll figures saved to {OUT_DIR}/")
