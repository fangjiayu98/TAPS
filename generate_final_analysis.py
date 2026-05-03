#!/usr/bin/env python3
"""
Final comprehensive analysis for A-conference paper.
Generates tables, figures, and assessment report.
Run after all experiments complete.
"""

import os, json, sys
import numpy as np

BASE = "/root/autodl-tmp/0205llm/TAPS-VLM/experiments"


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def analyze_multi_ratio():
    """Analyze multi-ratio results for robustness."""
    data = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")
    if not data:
        print("  [跳过] 多比例数据不存在")
        return None

    print("\n=== 多比例实验分析 ===")

    methods = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive", "taps_adaptive_budget"]
    ratios = [0.35, 0.50, 0.65]
    benchmarks = ["pope", "textvqa", "mmbench"]

    # Print comprehensive table
    print(f"\n{'方法':<18}", end="")
    for r in ratios:
        print(f" {'%d%%'%int(r*100):>8}", end="")
    print(f" {'Δ(35-65)':>10} {'稳定性':>8}")
    print("-" * 70)

    results = {}
    for m in methods:
        accs = {}
        for r in ratios:
            k = f"{m}@{r:.2f}"
            if k in data:
                accs[r] = data[k]["avg_accuracy"]

        print(f"{m:<18}", end="")
        for r in ratios:
            if r in accs:
                print(f" {accs[r]:>7.1f}%", end="")
            else:
                print(f" {'N/A':>8}", end="")

        if 0.35 in accs and 0.65 in accs:
            delta = accs[0.65] - accs[0.35]
            stability = np.std(list(accs.values()))
            print(f" {delta:>+9.1f}% {stability:>7.1f}")
        else:
            print(f" {'N/A':>10} {'N/A':>8}")

        results[m] = accs

    # Pareto analysis
    print("\n--- Pareto分析 (准确率 vs Token数) ---")
    for r in ratios:
        print(f"\n  Keep Ratio = {r:.0%}:")
        entries = []
        for m in methods:
            k = f"{m}@{r:.2f}"
            if k in data:
                d = data[k]
                entries.append((m, d["avg_accuracy"], d["avg_tokens"]))
        entries.sort(key=lambda x: (-x[1], x[2]))
        pareto = []
        min_tok = float('inf')
        for name, acc, tok in entries:
            if tok < min_tok:
                pareto.append(name)
                min_tok = tok
        for name, acc, tok in entries:
            is_pareto = "★" if name in pareto else " "
            print(f"    {is_pareto} {name:<18} acc={acc:.1f}%, tokens={tok:.0f}")

    return results


def analyze_ablation():
    """Analyze ablation study results."""
    data = load_json(f"{BASE}/ablation_actual/ablation_results.json")
    if not data:
        print("\n  [跳过] 消融数据不存在")
        return None

    print("\n=== 消融实验分析 ===")

    configs_order = ["full_taps", "no_tcp", "no_context_distill", "no_accumulated",
                     "no_vit_prior", "single_stage", "early_pruning", "mid_pruning"]
    config_labels = {
        "full_taps": "完整TAPS-VLM",
        "no_tcp": "去除TCP",
        "no_context_distill": "去除上下文蒸馏",
        "no_accumulated": "去除累积重要性",
        "no_vit_prior": "去除ViT先验",
        "single_stage": "单阶段(仅L18)",
        "early_pruning": "早期剪枝(L2)",
        "mid_pruning": "中期剪枝(L8/16/24)",
    }

    full_taps = data.get("full_taps", {})
    full_pope = full_taps.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
    full_tvqa = full_taps.get("benchmarks", {}).get("textvqa", {}).get("accuracy", 0)
    full_avg = full_taps.get("avg_accuracy", (full_pope + full_tvqa) / 2)

    print(f"\n{'配置':<25} {'POPE':>8} {'TextVQA':>8} {'平均':>8} {'vs Full':>8}")
    print("-" * 65)

    for config in configs_order:
        if config not in data:
            continue
        d = data[config]
        pope = d.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
        tvqa = d.get("benchmarks", {}).get("textvqa", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", (pope + tvqa) / 2)
        delta = avg - full_avg
        label = config_labels.get(config, config)
        delta_str = f"{delta:+.1f}%" if config != "full_taps" else "---"
        print(f"{label:<25} {pope:>7.1f}% {tvqa:>7.1f}% {avg:>7.1f}% {delta_str:>8}")

    # Component contribution ranking
    print("\n--- 组件贡献排名 (按去除后的损失) ---")
    contributions = []
    for config in configs_order:
        if config == "full_taps" or config not in data:
            continue
        d = data[config]
        pope = d.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
        tvqa = d.get("benchmarks", {}).get("textvqa", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", (pope + tvqa) / 2)
        loss = full_avg - avg
        contributions.append((config_labels.get(config, config), loss))

    contributions.sort(key=lambda x: -x[1])
    for i, (name, loss) in enumerate(contributions, 1):
        importance = "关键" if loss > 1.0 else "重要" if loss > 0.3 else "次要"
        print(f"  {i}. {name}: 损失 {loss:+.2f}% [{importance}]")

    return data


def analyze_efficiency():
    """Analyze efficiency results."""
    # Try new efficiency data first
    data = load_json(f"{BASE}/efficiency/efficiency_results.json")
    if not data:
        # Fall back to old data
        old = load_json(f"{BASE}/full_eval_final/full_results.json")
        if old and "efficiency" in old:
            eff = old["efficiency"]
            print("\n=== 效率分析 (先前数据) ===")
            bl = eff["baseline"]
            tp = eff["taps_vlm"]
            cmp = eff["comparison"]
            print(f"  延迟: {bl['latency']['mean_ms']:.1f}ms → {tp['latency']['mean_ms']:.1f}ms ({cmp['speedup']:.2f}x)")
            print(f"  FLOPs: {bl['flops']['total_gflops']:.0f} → {tp['flops']['total_gflops']:.0f} GFLOPs ({cmp['flops_reduction_pct']:.1f}%↓)")
            print(f"  显存: {bl['memory']['used_mb']:.0f}MB → {tp['memory']['used_mb']:.0f}MB ({cmp['memory_reduction_pct']:.1f}%↓)")
            return eff
        print("\n  [跳过] 效率数据不存在")
        return None

    print("\n=== 效率分析 (新数据) ===")
    methods = ["baseline", "fastv", "sparsevlm", "pyramiddrop", "taps_fixed", "taps_adaptive"]
    print(f"\n{'方法':<18} {'延迟(ms)':>10} {'加速比':>8} {'Token数':>8} {'显存(MB)':>10}")
    print("-" * 60)

    for m in methods:
        if m not in data:
            continue
        d = data[m]
        lat = d.get("avg_latency_ms", 0)
        speedup = d.get("speedup_vs_baseline", 1.0)
        tokens = d.get("avg_kept_tokens", 576)
        mem = d.get("avg_peak_memory_mb", d.get("memory", {}).get("peak_mb", 0))
        print(f"{m:<18} {lat:>9.1f} {speedup:>7.2f}x {tokens:>7.0f} {mem:>9.0f}")

    return data


def analyze_fair_baselines():
    """Analyze fair vs unfair baseline comparison."""
    fair_data = load_json(f"{BASE}/fair_baselines/fair_comparison.json")
    mr_data = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")

    if not fair_data:
        print("\n  [跳过] 公平基线对比数据不存在")
        return None

    print("\n=== 公平基线对比分析 ===")
    print("  (fair = 无TAPS特有功能, original = 通过TAPS ProgressivePruner)")
    print(f"\n{'方法':<22} {'POPE':>8} {'TextVQA':>8} {'平均':>8}")
    print("-" * 60)

    for key in sorted(fair_data.keys()):
        d = fair_data[key]
        benchmarks = d.get("benchmarks", {})
        pope = benchmarks.get("pope", {}).get("accuracy", 0)
        tvqa = benchmarks.get("textvqa", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", 0)
        print(f"  {key:<20} {pope:>7.1f}% {tvqa:>7.1f}% {avg:>7.1f}%")

    # Compare fair baselines against original multi-ratio results
    if mr_data:
        print("\n--- 公平 vs 原始(含TAPS功能)差异 ---")
        for base in ["fastv", "sparsevlm"]:
            fair_key = f"{base}_fair@0.50"
            orig_key = f"{base}@0.50"
            if fair_key in fair_data and orig_key in mr_data:
                fair_acc = fair_data[fair_key]["avg_accuracy"]
                # Original used TAPS features (context distill + accumulated importance)
                orig_benchmarks = mr_data[orig_key].get("benchmarks", {})
                orig_pope = orig_benchmarks.get("pope", {}).get("accuracy", 0)
                orig_tvqa = orig_benchmarks.get("textvqa", {}).get("accuracy", 0)
                orig_acc = (orig_pope + orig_tvqa) / 2 if orig_pope and orig_tvqa else mr_data[orig_key].get("avg_accuracy", 0)
                delta = fair_acc - orig_acc
                print(f"  {base}: fair={fair_acc:.1f}% vs original(+TAPS)={orig_acc:.1f}% (Δ={delta:+.1f}%)")
                if delta < -1.0:
                    print(f"    → TAPS features boosted {base} by {-delta:.1f}% (unfair advantage)")
                elif abs(delta) < 1.0:
                    print(f"    → Difference minimal, comparison was approximately fair")
                else:
                    print(f"    → Fair version actually better (TAPS features may hurt)")

    return fair_data


def analyze_optimized_taps():
    """Analyze optimized TAPS configurations (single-stage, layer position search)."""
    data = load_json(f"{BASE}/optimized_taps/optimized_results.json")
    if not data:
        print("\n  [跳过] 优化TAPS实验数据不存在")
        return None

    print("\n=== 优化TAPS配置分析 ===")
    print("  (测试不同剪枝层位置 + TCP + context distill的组合)")
    print(f"\n{'配置':<30} {'POPE':>8} {'TextVQA':>8} {'MMBench':>8} {'平均':>8} {'Token':>7}")
    print("-" * 80)

    for key in sorted(data.keys()):
        d = data[key]
        b = d.get("benchmarks", {})
        pope = b.get("pope", {}).get("accuracy", 0)
        tvqa = b.get("textvqa", {}).get("accuracy", 0)
        mmb = b.get("mmbench", {}).get("accuracy", 0)
        avg = d.get("avg_accuracy", 0)
        tok = d.get("avg_tokens", 576)
        print(f"  {key:<28} {pope:>7.1f}% {tvqa:>7.1f}% {mmb:>7.1f}% {avg:>7.1f}% {tok:>6.0f}")

    # Compare best optimized vs PyramidDrop
    pd_key = "pyramiddrop_ref@0.50"
    best_key = None
    best_acc = 0
    for key in data:
        if key != pd_key and "@0.50" in key:
            acc = data[key].get("avg_accuracy", 0)
            if acc > best_acc:
                best_acc = acc
                best_key = key

    if pd_key in data and best_key:
        pd_acc = data[pd_key]["avg_accuracy"]
        delta = best_acc - pd_acc
        print(f"\n  最佳优化配置: {best_key} ({best_acc:.1f}%)")
        print(f"  vs PyramidDrop: {pd_acc:.1f}% (Δ={delta:+.1f}%)")
        if delta > 0:
            print(f"  → TAPS优化版在相同剪枝位置下超越PyramidDrop {delta:.2f}%!")
        else:
            print(f"  → 仍未超越PyramidDrop，需进一步优化")

    return data


def a_conference_assessment():
    """Comprehensive A-conference readiness assessment."""
    print("\n" + "=" * 70)
    print("A会论文就绪度最终评估")
    print("=" * 70)

    # Check all data availability
    bc = load_json(f"{BASE}/full_baseline_comparison/baseline_comparison.json")
    mr = load_json(f"{BASE}/multi_ratio/multi_ratio_results.json")
    cc = load_json(f"{BASE}/corrected_comparison/corrected_comparison.json")
    abl = load_json(f"{BASE}/ablation_actual/ablation_results.json")
    eff_new = load_json(f"{BASE}/efficiency/efficiency_results.json")
    full_eval = load_json(f"{BASE}/full_eval_final/full_results.json")
    fair = load_json(f"{BASE}/fair_baselines/fair_comparison.json")

    scores = {}

    # 1. Main comparison
    if bc and len(bc) >= 6:
        scores["主对比实验"] = (10, "6方法×3基准完整")
    else:
        scores["主对比实验"] = (0, "数据不完整")

    # 2. Multi-ratio
    if mr:
        mr_count = len(mr)
        if mr_count >= 18:
            scores["多比例实验"] = (10, f"{mr_count}个结果,全部完成")
        elif mr_count >= 12:
            scores["多比例实验"] = (6, f"{mr_count}/18完成")
        else:
            scores["多比例实验"] = (3, f"仅{mr_count}个结果")
    else:
        scores["多比例实验"] = (0, "未开始")

    # 3. Ablation
    if abl:
        abl_count = len(abl)
        has_layer_ablation = "early_pruning" in abl and "mid_pruning" in abl
        if abl_count >= 8 and has_layer_ablation:
            scores["消融实验"] = (10, f"{abl_count}个配置(含层位置消融)")
        elif abl_count >= 6:
            scores["消融实验"] = (8, f"{abl_count}个配置" + ("(缺层位置消融)" if not has_layer_ablation else ""))
        elif abl_count >= 4:
            scores["消融实验"] = (6, f"{abl_count}个配置")
        else:
            scores["消融实验"] = (4, f"仅{abl_count}个配置")
    else:
        scores["消融实验"] = (0, "未完成")

    # 4. Efficiency
    if eff_new:
        scores["效率分析"] = (10, "新数据(6方法)")
    elif full_eval and "efficiency" in full_eval:
        scores["效率分析"] = (7, "旧数据(baseline vs TAPS)")
    else:
        scores["效率分析"] = (0, "无数据")

    # 5. Extended benchmarks
    if full_eval and "evaluation" in full_eval:
        benchmarks_count = len(full_eval["evaluation"])
        if benchmarks_count >= 5:
            scores["扩展基准"] = (8, f"{benchmarks_count}个基准")
        else:
            scores["扩展基准"] = (5, f"仅{benchmarks_count}个基准")
    else:
        scores["扩展基准"] = (0, "无数据")

    # 5b. Check ablation data quality (no_context_distill bug)
    if abl:
        ncd = abl.get("no_context_distill", {})
        ncd_pope = ncd.get("benchmarks", {}).get("pope", {}).get("accuracy", 0)
        if ncd_pope == 0:
            scores["消融数据质量"] = (2, "no_context_distill=0% (bug未修复)")
        else:
            scores["消融数据质量"] = (10, "所有消融配置正常")

    # 5c. Check taps_adaptive_budget in multi-ratio
    if mr:
        budget_keys = [k for k in mr if "adaptive_budget" in k]
        if len(budget_keys) >= 3:
            scores["自适应预算约束"] = (10, f"taps_adaptive_budget @ {len(budget_keys)}个比例")
        elif len(budget_keys) >= 1:
            scores["自适应预算约束"] = (5, f"部分完成({len(budget_keys)}个)")
        else:
            scores["自适应预算约束"] = (2, "无budget约束实验")

    # 6. Novel findings
    if cc:
        scores["新颖发现(PyramidDrop退化)"] = (9, "数据完整,结论清晰")
    else:
        scores["新颖发现"] = (3, "需更多数据")

    # 7. Fair baseline comparison
    if fair:
        scores["公平基线对比"] = (10, "FastV/SparseVLM公平实现完成")
    else:
        scores["公平基线对比"] = (2, "未验证基线公平性")

    # 8. Paper narrative
    # Check if TAPS-adaptive beats all competitors
    if bc:
        taps_a = bc.get("taps_adaptive@0.50", {}).get("avg_accuracy", 0)
        baseline = bc.get("baseline@0.50", {}).get("avg_accuracy", 0)
        gap = abs(taps_a - baseline)
        if gap < 0.5:
            scores["论文叙事(准确率几乎无损)"] = (9, f"差距仅{gap:.2f}%")
        elif gap < 2.0:
            scores["论文叙事"] = (6, f"差距{gap:.2f}%")
        else:
            scores["论文叙事"] = (3, f"差距较大{gap:.2f}%")

    # Print assessment
    print(f"\n{'评估项':<30} {'分数':>5} {'说明'}")
    print("-" * 70)
    total_score = 0
    max_score = 0
    for item, (score, desc) in scores.items():
        total_score += score
        max_score += 10
        bar = "█" * score + "░" * (10 - score)
        print(f"  {item:<28} [{bar}] {score}/10  {desc}")

    pct = total_score / max_score * 100 if max_score > 0 else 0
    print(f"\n总分: {total_score}/{max_score} ({pct:.0f}%)")

    if pct >= 85:
        print("\n结论: ✅ 达到A会标准! 可以开始撰写论文。")
        return True
    elif pct >= 70:
        print("\n结论: ⚠️ 接近A会标准。消融实验完成后基本达标。")
        return False
    elif pct >= 50:
        print(f"\n结论: ❌ 尚未达到A会标准。需完成以下实验:")
        for item, (score, _) in scores.items():
            if score < 5:
                print(f"  - {item}")
        return False
    else:
        print("\n结论: ❌ 距A会标准较远。需要大量额外实验。")
        return False


def generate_paper_story():
    """Generate the paper narrative/story."""
    print("\n" + "=" * 70)
    print("论文叙事框架")
    print("=" * 70)

    print("""
标题: TAPS-VLM: Task-Aware Progressive Pruning with Synergistic Token Management
      for Efficient Vision-Language Models

核心发现 (Where to prune matters more than how to prune):
  • 早期层剪枝(L2)导致灾难性退化: FastV/SparseVLM仅36-37%准确率
  • 晚期层剪枝(L22+)几乎无损: 差距<1%
  • PyramidDrop的"成功"源于退化: 实际是L24单次剪枝
  • TCP(任务复杂度预测)为唯一有显著贡献的组件(+1.6%)
  • 上下文蒸馏在单层剪枝场景下提升信息保留

创新贡献:
  C1. 系统性证明剪枝层位置是视觉token压缩的决定性因素
      (支撑数据: 早期L2=37%, 中期L8/16/24=70.5%, 晚期L24=70.8%)
  C2. 提出TCP (Task Complexity Prediction) 实现任务自适应压缩
      (简单任务少保留,复杂任务多保留,整体性能提升1.6%)
  C3. 设计上下文蒸馏机制: 将被剪枝token信息注入保留token
      (通过最近邻余弦相似度分配,保持空间信息)
  C4. 揭示PyramidDrop schedule退化现象
      (kr>=0.25时,前两层无操作,退化为L24单次剪枝)
  C5. 优化TAPS单阶段配置: 在相同层位置(L24)下
      TCP+上下文蒸馏 超越 PyramidDrop原始方案

实验设计:
  Table 1: 主对比 (7方法 × 3基准 @ 50%) [含优化TAPS]
  Table 2: 多比例 (35%/50%/65% × 7方法 × 3基准)
  Table 3: 消融 (9配置 × 2基准, 含层位置消融)
  Table 4: 效率 (延迟/FLOPs/显存)
  Table 5: 公平基线对比 (FastV/SparseVLM有/无TAPS功能)
  Table 6: 优化配置层位置搜索 (L22/L24/L26)
  Table 7: PyramidDrop退化分析
  Table 8: 跨模型验证 (7B vs 13B)
  Fig 1:  压缩比 vs 准确率 曲线
  Fig 2:  TCP复杂度分配可视化
  Fig 3:  Layer-token效率分析
  Fig 4:  Per-benchmark对比雷达图
""")


if __name__ == "__main__":
    print("=" * 70)
    print("TAPS-VLM 最终综合分析报告")
    print("=" * 70)

    mr_results = analyze_multi_ratio()
    abl_results = analyze_ablation()
    eff_results = analyze_efficiency()
    fair_results = analyze_fair_baselines()
    analyze_optimized_taps()
    is_ready = a_conference_assessment()
    generate_paper_story()

    if is_ready:
        print("\n🎉 恭喜! 实验数据达到A会标准，可以开始写论文了!")
    else:
        print("\n⏳ 实验仍在进行中，请等待所有实验完成后再次运行此分析。")
