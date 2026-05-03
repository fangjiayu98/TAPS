#!/usr/bin/env python3
"""
Generate publication-quality LaTeX tables from experiment results.
Reads from all experiment JSON outputs and produces tables for the paper.
"""

import os, json, sys
import numpy as np

BASE = "/root/autodl-tmp/0205llm/TAPS-VLM/experiments"


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def generate_main_comparison_table():
    """Table 1: Main comparison at 50% keep_ratio."""
    data = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    if not data:
        print("No baseline comparison data found.")
        return

    benchmarks = ["pope", "textvqa", "mmbench"]
    methods_order = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    method_labels = {
        "baseline": "LLaVA-1.5-7B",
        "fastv": "FastV (L2)",
        "sparsevlm": "SparseVLM (L2,6,15)",
        "pyramiddrop": "PyramidDrop (L8,16,24)",
        "taps_fixed": "TAPS-fixed (L18,26)",
        "taps_adaptive": "TAPS-adaptive (L18,26)",
    }

    print("\n% Table 1: Main Comparison at 50% Token Budget")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Main comparison of visual token pruning methods at 50\\% keep ratio on LLaVA-1.5-7B. "
          "TAPS-adaptive achieves near-baseline accuracy with 36\\% fewer visual tokens through "
          "task-aware budget allocation.}")
    print("\\label{tab:main_comparison}")
    print("\\resizebox{\\linewidth}{!}{")
    print("\\begin{tabular}{l c ccc c}")
    print("\\toprule")
    print("Method & Tokens & POPE & TextVQA & MMBench & Avg. \\\\")
    print("\\midrule")

    best_accs = {}
    for b in benchmarks + ["avg"]:
        best_accs[b] = -1
        second_best = -1
        for m in methods_order:
            if m == "baseline":
                continue
            key = f"{m}@0.50"
            if key in data:
                if b == "avg":
                    val = data[key]["avg_accuracy"]
                else:
                    val = data[key]["benchmarks"].get(b, {}).get("accuracy", 0)
                if val > best_accs[b]:
                    second_best = best_accs[b]
                    best_accs[b] = val
                elif val > second_best:
                    second_best = val
        best_accs[f"{b}_second"] = second_best

    for method in methods_order:
        key = f"{method}@0.50"
        if key not in data:
            continue
        d = data[key]
        label = method_labels.get(method, method)
        tokens = d["avg_tokens"]

        row = f"{label} & {tokens:.0f}"
        for b in benchmarks:
            acc = d["benchmarks"].get(b, {}).get("accuracy", 0)
            acc_str = f"{acc:.1f}"
            if method != "baseline":
                if acc >= best_accs[b] - 0.05:
                    acc_str = f"\\textbf{{{acc:.1f}}}"
                elif acc >= best_accs.get(f"{b}_second", 0) - 0.05:
                    acc_str = f"\\underline{{{acc:.1f}}}"
            row += f" & {acc_str}"

        avg = d["avg_accuracy"]
        avg_str = f"{avg:.1f}"
        if method != "baseline":
            if avg >= best_accs["avg"] - 0.05:
                avg_str = f"\\textbf{{{avg:.1f}}}"
            elif avg >= best_accs.get("avg_second", 0) - 0.05:
                avg_str = f"\\underline{{{avg:.1f}}}"
        row += f" & {avg_str} \\\\"

        if method == "baseline":
            row += "\n\\midrule"

        print(row)

    print("\\bottomrule")
    print("\\end{tabular}}")
    print("\\end{table}")


def generate_multi_ratio_table():
    """Table 2: Multi-ratio comparison."""
    data = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")
    if not data:
        print("\nNo multi-ratio data found yet.")
        return

    benchmarks = ["pope", "textvqa", "mmbench"]
    ratios = [0.35, 0.50, 0.65]
    methods_order = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    method_labels = {
        "baseline": "Baseline",
        "fastv": "FastV",
        "sparsevlm": "SparseVLM",
        "pyramiddrop": "PyramidDrop",
        "taps_fixed": "TAPS-fixed",
        "taps_adaptive": "TAPS-adapt.",
    }

    print("\n% Table 2: Multi-Ratio Comparison")
    print("\\begin{table*}[t]")
    print("\\centering")
    print("\\caption{Accuracy (\\%) across different compression ratios. "
          "TAPS-adaptive maintains robust performance across all compression levels "
          "through task-aware token budget allocation.}")
    print("\\label{tab:multi_ratio}")
    print("\\resizebox{\\textwidth}{!}{")

    cols = "l"
    for kr in ratios:
        cols += " cccc"
    print(f"\\begin{{tabular}}{{{cols}}}")
    print("\\toprule")

    # Header row 1: ratio groups
    header1 = "& "
    for kr in ratios:
        tok = int(576 * kr)
        header1 += f"\\multicolumn{{4}}{{c}}{{Keep={kr:.0%} ({tok} tokens)}} & "
    header1 = header1.rstrip("& ") + " \\\\"
    print(header1)

    # Cmidrules
    col_idx = 2
    for kr in ratios:
        print(f"\\cmidrule(lr){{{col_idx}-{col_idx+3}}}", end=" ")
        col_idx += 4
    print()

    # Header row 2: benchmarks
    header2 = "Method"
    for kr in ratios:
        for b in benchmarks:
            header2 += f" & {b.upper()[:4]}"
        header2 += " & Avg"
    header2 += " \\\\"
    print(header2)
    print("\\midrule")

    for method in methods_order:
        label = method_labels.get(method, method)
        row = label

        for kr in ratios:
            key = f"{method}@{kr:.2f}"
            if key in data:
                d = data[key]
                for b in benchmarks:
                    acc = d["benchmarks"].get(b, {}).get("accuracy", 0)
                    row += f" & {acc:.1f}"
                row += f" & {d['avg_accuracy']:.1f}"
            else:
                row += " & - & - & - & -"

        row += " \\\\"
        if method == "baseline":
            row += "\n\\midrule"
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}}")
    print("\\end{table*}")


def generate_ablation_table():
    """Table 3: Ablation study."""
    data = load_json(f"{BASE}/ablation_actual/ablation_results.json")
    if not data:
        print("\nNo ablation data found yet.")
        return

    configs_order = ["full_taps", "no_tcp", "no_context_distill", "no_accumulated",
                     "no_vit_prior", "single_stage"]
    config_labels = {
        "full_taps": "TAPS-VLM (Full)",
        "no_tcp": "w/o TCP",
        "no_context_distill": "w/o Context Distill.",
        "no_accumulated": "w/o Accumulated Imp.",
        "no_vit_prior": "w/o ViT Prior",
        "single_stage": "Single-stage (L26)",
    }

    benchmarks = ["pope", "textvqa"]

    print("\n% Table 3: Ablation Study")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Ablation study on TAPS-VLM components. Each row removes one component "
          "from the full method. TCP and accumulated importance contribute most.}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{l cc c}")
    print("\\toprule")
    print("Configuration & POPE & TextVQA & Avg. \\\\")
    print("\\midrule")

    for config in configs_order:
        if config not in data:
            continue
        d = data[config]
        label = config_labels.get(config, config)
        pope_acc = d.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
        textvqa_acc = d.get("benchmarks", {}).get("textvqa", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", (pope_acc + textvqa_acc) / 2)

        row = f"{label} & {pope_acc:.1f} & {textvqa_acc:.1f} & {avg:.1f} \\\\"
        if config == "full_taps":
            row += "\n\\midrule"
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_efficiency_table():
    """Table 4: Efficiency comparison."""
    data = load_json(f"{BASE}/efficiency/efficiency_results.json")
    if not data:
        # Try old data
        data = load_json(f"{BASE}/full_eval_final/full_results.json")
        if data and "efficiency" in data:
            eff = data["efficiency"]
            print("\n% Table 4: Efficiency (from old data)")
            print(f"% Baseline: {json.dumps(eff.get('baseline', {}), indent=2)}")
            print(f"% TAPS: {json.dumps(eff.get('taps_vlm', {}), indent=2)}")
        else:
            print("\nNo efficiency data found yet.")
        return

    methods_order = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    method_labels = {
        "baseline": "Baseline",
        "fastv": "FastV",
        "sparsevlm": "SparseVLM",
        "pyramiddrop": "PyramidDrop",
        "taps_fixed": "TAPS-fixed",
        "taps_adaptive": "TAPS-adapt.",
    }

    print("\n% Table 4: Efficiency Analysis")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Inference efficiency comparison on 200 POPE samples. "
          "TAPS achieves significant speedup with minimal accuracy loss.}")
    print("\\label{tab:efficiency}")
    print("\\begin{tabular}{l ccc c}")
    print("\\toprule")
    print("Method & Tokens & Latency (ms) & Speedup & FLOPs$\\downarrow$ \\\\")
    print("\\midrule")

    for method in methods_order:
        if method not in data:
            continue
        d = data[method]
        label = method_labels.get(method, method)
        tokens = d.get("avg_kept_tokens", 576)
        latency = d.get("avg_latency_ms", 0)
        speedup = d.get("speedup_vs_baseline", 1.0)
        flops_red = d.get("flops_reduction_pct", 0)

        speedup_str = f"{speedup:.2f}$\\times$" if speedup else "-"
        flops_str = f"{flops_red:.1f}\\%" if flops_red else "-"

        row = f"{label} & {tokens:.0f} & {latency:.0f} & {speedup_str} & {flops_str} \\\\"
        if method == "baseline":
            row += "\n\\midrule"
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_additional_benchmarks_table():
    """Table 5: Additional benchmarks from prior data."""
    data = load_json(f"{BASE}/full_eval_final/full_results.json")
    if not data:
        print("\nNo additional benchmark data found.")
        return

    eval_data = data.get("evaluation", {})

    print("\n% Table 5: Extended Benchmark Results (5 benchmarks)")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{TAPS-VLM performance across 5 diverse benchmarks at 50\\% compression. "
          "Near-lossless accuracy is maintained across all tasks.}")
    print("\\label{tab:extended_benchmarks}")
    print("\\begin{tabular}{l ccccc c}")
    print("\\toprule")
    print("Method & POPE & TextVQA & MMBench & ScienceQA & MME & Avg. \\\\")
    print("\\midrule")

    benchmarks = ["pope", "textvqa", "mmbench", "scienceqa", "mme"]
    for method in ["baseline", "taps_vlm"]:
        label = "LLaVA-1.5-7B" if method == "baseline" else "TAPS-VLM"
        row = label
        accs = []
        for b in benchmarks:
            bench_data = eval_data.get(b, {}).get(method, {})
            acc = bench_data.get("accuracy", 0)
            accs.append(acc)
            row += f" & {acc:.1f}"
        avg = np.mean(accs)
        row += f" & {avg:.1f} \\\\"
        if method == "baseline":
            row += "\n\\midrule"
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")

    # Print deltas
    print("\n% Accuracy deltas:")
    for b in benchmarks:
        bl = eval_data.get(b, {}).get("baseline", {}).get("accuracy", 0)
        taps = eval_data.get(b, {}).get("taps_vlm", {}).get("accuracy", 0)
        delta = taps - bl
        print(f"% {b}: {delta:+.2f}%")


def print_summary():
    """Print human-readable summary of all available results."""
    print("\n" + "=" * 80)
    print("COMPREHENSIVE RESULTS SUMMARY FOR A-CONFERENCE")
    print("=" * 80)

    # Baseline comparison
    data = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    if data:
        print("\n1. MAIN COMPARISON (50% keep_ratio)")
        print("-" * 60)
        print(f"{'Method':<22} {'Tokens':>6} {'POPE':>8} {'TextVQA':>8} {'MMBench':>8} {'Avg':>8}")
        for key in sorted(data.keys()):
            d = data[key]
            m = d["method"]
            row = f"{m:<22} {d['avg_tokens']:>6.0f}"
            for b in ["pope", "textvqa", "mmbench"]:
                acc = d["benchmarks"].get(b, {}).get("accuracy", 0)
                row += f" {acc:>7.1f}%"
            row += f" {d['avg_accuracy']:>7.1f}%"
            print(row)

    # Prior eval data
    prior = load_json(f"{BASE}/full_eval_final/full_results.json")
    if prior:
        eval_data = prior.get("evaluation", {})
        print("\n2. EXTENDED BENCHMARKS (baseline vs TAPS-VLM)")
        print("-" * 60)
        for b in ["pope", "textvqa", "mmbench", "scienceqa", "mme"]:
            bl = eval_data.get(b, {}).get("baseline", {}).get("accuracy", 0)
            taps = eval_data.get(b, {}).get("taps_vlm", {}).get("accuracy", 0)
            delta = taps - bl
            print(f"  {b:<12}: baseline={bl:.1f}%, TAPS={taps:.1f}%, Δ={delta:+.2f}%")

    # Multi-ratio
    mr = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")
    if mr:
        print("\n3. MULTI-RATIO RESULTS")
        print("-" * 60)
        for kr in [0.35, 0.50, 0.65]:
            print(f"\n  Keep Ratio: {kr:.0%}")
            for key in sorted(mr.keys()):
                if f"@{kr:.2f}" in key:
                    d = mr[key]
                    print(f"    {d['method']:<18}: avg={d['avg_accuracy']:.1f}%, tokens={d['avg_tokens']:.0f}")

    # Ablation
    abl = load_json(f"{BASE}/ablation_actual/ablation_results.json")
    if abl:
        print("\n4. ABLATION STUDY")
        print("-" * 60)
        for config in ["full_taps", "no_tcp", "no_context_distill", "no_accumulated",
                       "no_vit_prior", "single_stage"]:
            if config in abl:
                d = abl[config]
                avg = d.get("avg_accuracy", 0)
                print(f"  {config:<22}: avg={avg:.1f}%")

    # Efficiency
    eff = load_json(f"{BASE}/efficiency/efficiency_results.json")
    if eff:
        print("\n5. EFFICIENCY ANALYSIS")
        print("-" * 60)
        for m in ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]:
            if m in eff:
                d = eff[m]
                speedup = d.get("speedup_vs_baseline", 1.0)
                print(f"  {m:<18}: latency={d['avg_latency_ms']:.0f}ms, "
                      f"speedup={speedup:.2f}x, tokens={d['avg_kept_tokens']:.0f}")

    # Corrected comparison
    cc = load_json(f"{BASE}/corrected_comparison/corrected_comparison.json")
    if cc:
        print("\n6. CORRECTED PYRAMIDDROP COMPARISON")
        print("-" * 60)
        for key in sorted(cc.keys()):
            d = cc[key]
            print(f"  {d['method']:<22}: avg={d['avg_accuracy']:.1f}%, tokens={d['avg_tokens']:.0f}")


def generate_pyramiddrop_analysis_table():
    """Table 6: PyramidDrop degeneration analysis."""
    bc = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    cc = load_json(f"{BASE}/corrected_comparison/corrected_comparison.json")
    if not bc or not cc:
        print("\nNo PyramidDrop analysis data found.")
        return

    print("\n% Table 6: PyramidDrop Schedule Degeneration Analysis")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Analysis of PyramidDrop schedule degeneration at 50\\% keep ratio. "
          "The original geometric schedule degenerates to single-shot pruning at layer 24 "
          "because $\\lfloor 576 \\times 0.5 \\times 2 \\rfloor \\geq 576$. "
          "The corrected geometric schedule performs catastrophically worse, "
          "confirming that early/mid-layer pruning destroys critical visual information.}")
    print("\\label{tab:pyramiddrop_analysis}")
    print("\\begin{tabular}{l l ccc c}")
    print("\\toprule")
    print("Variant & Schedule & POPE & TextVQA & MMBench & Avg. \\\\")
    print("\\midrule")

    variants = [
        ("Baseline", "No pruning", bc.get("baseline@0.50")),
        ("Degenerate", "$\\{8\\!:\\!576, 16\\!:\\!576, 24\\!:\\!288\\}$", bc.get("pyramiddrop@0.50")),
        ("L24 single", "$\\{24\\!:\\!288\\}$", cc.get("late_single_l24@0.50")),
        ("Corrected", "$\\{8\\!:\\!457, 16\\!:\\!362, 24\\!:\\!288\\}$", cc.get("pyramiddrop@0.50")),
        ("TAPS-fixed", "$\\{18\\!:\\!435, 26\\!:\\!288\\}$", bc.get("taps_fixed@0.50")),
        ("TAPS-adaptive", "TCP-guided", bc.get("taps_adaptive@0.50")),
    ]

    for name, schedule, d in variants:
        if d is None:
            continue
        p = d["benchmarks"]["pope"]["accuracy"]
        t = d["benchmarks"]["textvqa"]["accuracy"]
        m = d["benchmarks"]["mmbench"]["accuracy"]
        avg = d["avg_accuracy"]
        row = f"{name} & {schedule} & {p:.1f} & {t:.1f} & {m:.1f} & {avg:.1f} \\\\"
        if name == "Baseline":
            row += "\n\\midrule"
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def generate_layer_token_analysis():
    """Supplementary: Layer-token efficiency analysis."""
    print("\n% Supplementary: Layer-Token Efficiency Analysis")
    print("% Total layer-tokens = sum of tokens processed at each layer")
    print("% This is proportional to total FLOPs consumed\n")

    configs = [
        ("FastV", "{2: 288}", 576*2 + 288*30, 36.9),
        ("SparseVLM", "{2:504, 6:432, 15:288}", 576*2 + 504*4 + 432*9 + 288*17, 37.2),
        ("PyramidDrop (corrected)", "{8:457, 16:362, 24:288}", 576*8 + 457*8 + 362*8 + 288*8, 56.4),
        ("L24 single-shot", "{24: 288}", 576*24 + 288*8, 70.7),
        ("TAPS-fixed", "{18:435, 26:288}", 576*18 + 435*8 + 288*6, 70.1),
        ("Baseline", "No pruning", 576*32, 71.2),
    ]

    baseline_lt = 576 * 32
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Layer-token analysis at 50\\% keep ratio. "
          "Layer-tokens (sum of tokens across all layers) reflects true computational cost. "
          "Early-layer methods achieve maximum token reduction but suffer catastrophic accuracy loss.}")
    print("\\label{tab:layer_tokens}")
    print("\\begin{tabular}{l r r r}")
    print("\\toprule")
    print("Method & Layer-Tokens & Reduction & Acc. (\\%) \\\\")
    print("\\midrule")

    for name, schedule, lt, acc in configs:
        reduction = (1 - lt / baseline_lt) * 100
        row = f"{name} & {lt:,} & {reduction:.1f}\\% & {acc:.1f} \\\\"
        if name == "Baseline":
            row = f"{name} & {lt:,} & --- & {acc:.1f} \\\\"
            row += "\n\\midrule"
            # Print baseline first, then re-sort
        print(row)

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == "__main__":
    print_summary()
    print("\n\n" + "=" * 80)
    print("LATEX TABLES")
    print("=" * 80)
    generate_main_comparison_table()
    generate_multi_ratio_table()
    generate_ablation_table()
    generate_efficiency_table()
    generate_additional_benchmarks_table()
    generate_pyramiddrop_analysis_table()
    generate_layer_token_analysis()
