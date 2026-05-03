#!/usr/bin/env python3
"""
TAPS-VLM: Publication-Quality Figures (CVPR/NeurIPS Style v4)
Balanced mix of curves, heatmaps, and point-based charts.
Emphasis on smooth continuous curves where data supports it.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib import patheffects
from scipy.interpolate import make_interp_spline
import os

# ============================================================
# Global Style — Clean, Minimalist, Top-Venue
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'axes.titleweight': 'normal',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'legend.frameon': True,
    'legend.edgecolor': '#cccccc',
    'legend.fancybox': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.6,
    'lines.markersize': 6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

OUTPUT_DIR = 'paper_figures_v3'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Nature-style muted palette ──
C = {
    'baseline':    '#4477AA',  # blue
    'fastv':       '#EE6677',  # rose
    'sparsevlm':   '#CCBB44',  # olive
    'pyramiddrop': '#228833',  # green
    'taps_fixed':  '#AA3377',  # wine
    'taps_adapt':  '#66CCEE',  # cyan
}
GRAY = '#888888'
LIGHT = '#F2F2F2'
DARK = '#333333'

MK = {'baseline': 's', 'fastv': 'v', 'sparsevlm': 'D',
      'pyramiddrop': '^', 'taps_fixed': 'o', 'taps_adapt': 'P'}

SHORT = {'baseline': 'Baseline', 'fastv': 'FastV', 'sparsevlm': 'SparseVLM',
         'pyramiddrop': 'PyramidDrop', 'taps_fixed': 'TAPS (Fixed)',
         'taps_adapt': 'TAPS (Adaptive)'}

# ============================================================
# Data loading
# ============================================================
def load_json(p):
    with open(p) as f: return json.load(f)

print("Loading data…")
main_res   = load_json('experiments/fixed_v5/main_results.json')
ablation   = load_json('experiments/fixed_v5/ablation_results.json')
efficiency = load_json('experiments/fixed_v5/efficiency_results.json')
bootstrap  = load_json('experiments/fixed_v5/bootstrap_ci/bootstrap_ci_results.json')
layer_pos  = load_json('experiments/final_v4/layer_position_results.json')
multi_rat  = load_json('experiments/multi_ratio/multi_ratio_results.json')
fair_comp  = load_json('experiments/fair_layer_comparison_full/fair_comparison_results.json')
entropy_simple = load_json('experiments/p0/entropy/attention_entropy.json')
entropy_full   = load_json('experiments/attention_entropy/attention_entropy_results.json')
model_13b  = load_json('experiments/p0/13b/eval_13b.json')
compress_curves = load_json('experiments/final_v4/compression_curves.json')
print("Done.")

def save(fig, name):
    fig.savefig(f'{OUTPUT_DIR}/{name}.pdf')
    fig.savefig(f'{OUTPUT_DIR}/{name}.png')
    print(f"  ✓ {name}")
    plt.close(fig)

def label(ax, txt, x=-0.06, y=1.06):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='top', ha='right')

def hgrid(ax, alpha=0.25):
    ax.yaxis.grid(True, linestyle='-', linewidth=0.4, alpha=alpha, color='#cccccc')
    ax.set_axisbelow(True)

def smooth_curve(x, y, num=200):
    """Smooth a curve using cubic spline interpolation."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if len(x) < 4:
        return x, y
    x_new = np.linspace(x.min(), x.max(), num)
    spl = make_interp_spline(x, y, k=3)
    y_new = spl(x_new)
    return x_new, y_new


# ============================================================
# Fig 1  Radar — 6-benchmark performance profile
# ============================================================
def fig1():
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    benchmarks = ['pope','textvqa','mmbench','gqa','mme','scienceqa']
    blabels = ['POPE','TextVQA','MMBench','GQA','MME','ScienceQA']
    methods = ['baseline','fastv','sparsevlm','pyramiddrop','taps_fixed','taps_adaptive']
    cmap = {**C, 'taps_adaptive': C['taps_adapt']}

    angles = np.linspace(0, 2*np.pi, len(benchmarks), endpoint=False).tolist()
    angles += angles[:1]

    for m in methods:
        mk = m.replace('taps_adaptive','taps_adapt')
        vals = []
        for b in benchmarks:
            k = f"{m}_{b}"
            vals.append(main_res[k]['accuracy'] if k in main_res else 0)
        vals += vals[:1]
        lw = 2.4 if 'taps' in m else 1.0
        al = 1.0 if 'taps' in m else 0.45
        ls = '-' if 'taps' in m else '--'
        ax.plot(angles, vals, linestyle=ls, linewidth=lw, color=cmap[mk],
                label=SHORT.get(mk, SHORT.get(m,m)), alpha=al, marker='', zorder=3 if 'taps' in m else 2)
        if 'taps' in m:
            ax.fill(angles, vals, alpha=0.06, color=cmap[mk])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(blabels, fontsize=11)
    ax.set_ylim(15, 90)
    ax.set_yticks([30, 50, 70, 90])
    ax.set_yticklabels(['30','50','70','90'], fontsize=8, color=GRAY)
    ax.spines['polar'].set_linewidth(0.4)
    ax.spines['polar'].set_color('#cccccc')
    for g in ax.yaxis.get_gridlines():
        g.set_linewidth(0.3); g.set_color('#dddddd')

    ax.legend(loc='upper right', bbox_to_anchor=(1.35,1.12), fontsize=9,
              framealpha=0.95, handlelength=2.5)
    save(fig, 'fig01_radar')


# ============================================================
# Fig 2  Multi-metric attention dynamics — 4-panel ribbon curves
# ============================================================
def fig2():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    layers = list(range(32))
    metrics = [
        ('attention_entropy', 'Attention Entropy (bits)', '#4477AA', (2.5, 6.5)),
        ('topk_attention_mass', 'Top-10% Attention Mass', '#AA3377', (0.2, 0.95)),
        ('gini_coefficient', 'Gini Coefficient', '#228833', (0.25, 0.95)),
        ('hidden_state_cosine_similarity', 'Hidden State Cosine Sim.', '#EE6677', (0.45, 1.02)),
    ]
    panel_labels = ['(a)', '(b)', '(c)', '(d)']

    for idx, (key, ylabel, color, ylim) in enumerate(metrics):
        ax = axes[idx//2][idx%2]
        means = entropy_full[key]['mean']
        stds = entropy_full[key]['std']

        # smooth the curve
        x_sm, y_sm = smooth_curve(layers, means)
        _, s_sm = smooth_curve(layers, stds)

        # ribbon
        ax.fill_between(x_sm, y_sm - s_sm, y_sm + s_sm, alpha=0.15, color=color, linewidth=0)
        # main curve
        ax.plot(x_sm, y_sm, '-', color=color, linewidth=2.2)
        # raw data points (small, subtle)
        ax.plot(layers, means, 'o', color=color, markersize=2.5, alpha=0.5, zorder=3)

        # mark FastV / TAPS positions
        ax.axvline(2, color='#EE6677', linestyle=':', linewidth=1, alpha=0.6)
        ax.axvline(18, color='#AA3377', linestyle=':', linewidth=1, alpha=0.6)
        if idx == 0:
            ax.text(2.8, ylim[1]*0.95, 'FastV\n(L2)', fontsize=7.5, color='#EE6677', fontweight='bold', va='top')
            ax.text(18.8, ylim[1]*0.95, 'TAPS\n(L18)', fontsize=7.5, color='#AA3377', fontweight='bold', va='top')

        # shade unstable zone
        ax.axvspan(0, 4, alpha=0.06, color='#EE6677')
        # shade stable zone
        ax.axvspan(12, 20, alpha=0.06, color='#228833')

        ax.set_xlim(-0.5, 31.5)
        ax.set_ylim(ylim)
        ax.set_xlabel('Layer Index')
        ax.set_ylabel(ylabel, color=color)
        ax.tick_params(axis='y', colors=color)
        label(ax, panel_labels[idx], x=-0.08)
        hgrid(ax, 0.15)

    plt.tight_layout(h_pad=2.5, w_pad=2.5)
    save(fig, 'fig02_attention_dynamics')


# ============================================================
# Fig 3  Layer position accuracy curves (smooth)
# ============================================================
def fig3():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    layer_cfgs = [2, 4, 8, 12, 16, 18, 22, 26]
    bench_info = {
        'pope':    ('#EE6677', 'o', 'POPE'),
        'textvqa': ('#4477AA', 's', 'TextVQA'),
        'mmbench': ('#228833', '^', 'MMBench'),
    }

    for b, (color, marker, bname) in bench_info.items():
        accs = []
        for l in layer_cfgs:
            k = f"layer_{l}_{b}"
            accs.append(layer_pos[k]['accuracy'] if k in layer_pos else None)
        valid = [(l, a) for l, a in zip(layer_cfgs, accs) if a is not None]
        if not valid:
            continue
        ls, acs = zip(*valid)

        # smooth curve
        x_sm, y_sm = smooth_curve(ls, acs, 150)
        ax.plot(x_sm, y_sm, '-', color=color, linewidth=2.2, alpha=0.85)
        # data points
        ax.plot(ls, acs, marker, color=color, markersize=7, markeredgecolor='white',
                markeredgewidth=1.2, zorder=5, label=bname)

    # mark FastV / TAPS
    ax.axvline(2, color='#EE6677', linestyle=':', linewidth=1.2, alpha=0.6)
    ax.axvline(18, color='#AA3377', linestyle=':', linewidth=1.2, alpha=0.6)
    ax.text(2.5, 82, 'FastV (L2)', fontsize=9, color='#EE6677', fontweight='bold')
    ax.text(18.5, 82, 'TAPS (L18)', fontsize=9, color='#AA3377', fontweight='bold')

    # shade unstable / stable
    ax.axvspan(0, 4, alpha=0.06, color='#EE6677')
    ax.axvspan(12, 20, alpha=0.06, color='#228833')

    # annotate the big jump
    ax.annotate('', xy=(16, 69), xytext=(2, 40),
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=1.5, ls='--'))
    ax.text(9, 50, '+29.2pp', fontsize=10, color=GRAY, fontweight='bold',
            ha='center', fontstyle='italic')

    ax.set_xlabel('Pruning Layer Index')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xlim(0, 28)
    ax.set_ylim(25, 85)
    ax.legend(loc='lower right', fontsize=9, framealpha=0.95)
    hgrid(ax, 0.2)
    save(fig, 'fig03_layer_accuracy_curves')


# ============================================================
# Fig 4  Fair comparison heatmap
# ============================================================
def fig4():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    methods = ['fastv_L2_original','pyramiddrop_L8_16_24_original',
               'random_L18','fastv_L18','pyramiddrop_L10_18','taps_L18_full']
    mlabels = ['FastV (L2, orig.)','PyramidDrop\n(L8/16/24, orig.)',
               'Random @L18','FastV @L18','PyramidDrop\n@L10/18','TAPS @L18']
    benches = ['pope','textvqa','mmbench','gqa']
    blabs = ['POPE','TextVQA','MMBench','GQA']
    bl = {b: fair_comp[f"baseline__{b}"]['accuracy'] for b in benches}

    mat = np.zeros((len(methods), len(benches)))
    for i,m in enumerate(methods):
        for j,b in enumerate(benches):
            mat[i,j] = fair_comp[f"{m}__{b}"]['accuracy'] - bl[b]

    im = ax.imshow(mat, cmap='RdBu_r', aspect='auto', vmin=-48, vmax=3)
    ax.set_xticks(range(len(benches))); ax.set_xticklabels(blabs)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(mlabels, fontsize=9)

    # divider
    ax.axhline(y=1.5, color='white', linewidth=2.5)

    for i in range(len(methods)):
        for j in range(len(benches)):
            v = mat[i,j]
            c = 'white' if v < -15 else DARK
            ax.text(j, i, f'{v:+.1f}', ha='center', va='center',
                    fontsize=9, fontweight='bold', color=c)

    cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    cb.set_label('Δ Accuracy vs Baseline (%)', fontsize=10)
    cb.ax.tick_params(labelsize=9)

    ax.text(-0.75, 0.5, 'Original', fontsize=8, ha='center', va='center',
            color='#EE6677', fontstyle='italic', fontweight='bold')
    ax.text(-0.75, 3.5, 'Aligned\n@L18', fontsize=8, ha='center', va='center',
            color='#228833', fontstyle='italic', fontweight='bold')

    save(fig, 'fig04_fair_heatmap')


# ============================================================
# Fig 5  Compression curves — fine-grained (7 KR points, smooth)
# ============================================================
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    benchmarks = ['pope', 'textvqa', 'mmbench']
    btitles = ['POPE', 'TextVQA', 'MMBench']
    krs = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    method_info = {
        'taps_fixed':    (C['taps_fixed'], 'o', 'TAPS (Fixed)', 2.2, 1.0),
        'taps_adaptive': (C['taps_adapt'], 'P', 'TAPS (Adaptive)', 2.2, 1.0),
    }

    for idx, (bench, title) in enumerate(zip(benchmarks, btitles)):
        ax = axes[idx]

        # baseline reference band
        blk = "baseline@0.50"
        if blk in multi_rat:
            ba = multi_rat[blk]['benchmarks'].get(bench, {}).get('accuracy', None)
            if ba:
                ax.axhspan(ba - 0.5, ba + 0.5, color=C['baseline'], alpha=0.12)
                ax.axhline(ba, color=C['baseline'], linewidth=1.2, linestyle='--', alpha=0.6)
                if idx == 0:
                    ax.text(0.22, ba + 1.2, 'Baseline', fontsize=8, color=C['baseline'])

        for m, (color, marker, mname, lw, al) in method_info.items():
            accs = []; vkrs = []
            for kr in krs:
                k = f"{m}@{kr:.2f}_{bench}"
                if k in compress_curves:
                    accs.append(compress_curves[k]['accuracy'])
                    vkrs.append(kr)
            if len(vkrs) < 3:
                continue

            # smooth curve through 7 points
            x_sm, y_sm = smooth_curve(vkrs, accs, 100)
            ax.plot(x_sm, y_sm, '-', color=color, linewidth=lw, alpha=al)
            # fill under TAPS curves
            ax.fill_between(x_sm, y_sm, alpha=0.06, color=color)
            # data markers
            ax.plot(vkrs, accs, marker, color=color, markersize=6,
                    markeredgecolor='white', markeredgewidth=1, zorder=5,
                    label=mname if idx == 0 else None)

        # set y-range per benchmark to show curve detail
        all_accs = []
        for m in method_info:
            for kr in krs:
                k = f"{m}@{kr:.2f}_{bench}"
                if k in compress_curves:
                    all_accs.append(compress_curves[k]['accuracy'])
        if all_accs:
            ymin = min(all_accs) - 5
            ymax = max(all_accs) + 8
            # also include baseline
            blk2 = "baseline@0.50"
            if blk2 in multi_rat and bench in multi_rat[blk2]['benchmarks']:
                ba2 = multi_rat[blk2]['benchmarks'][bench]['accuracy']
                ymax = max(ymax, ba2 + 5)
            ax.set_ylim(ymin, ymax)

        ax.set_xlabel('Keep Ratio')
        if idx == 0:
            ax.set_ylabel('Accuracy (%)')
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xticklabels(['20%', '40%', '60%', '80%'])
        label(ax, f'({chr(97+idx)})')
        ax.set_title(title, fontsize=11, fontstyle='italic', pad=6)
        hgrid(ax, 0.2)

    axes[0].legend(fontsize=8, loc='lower right', framealpha=0.95)
    plt.tight_layout()
    save(fig, 'fig05_compression_curves')


# ============================================================
# Fig 6  Performance drop — lollipop chart
# ============================================================
def fig6():
    fig, ax = plt.subplots(figsize=(7, 4))
    benchmarks = ['pope','textvqa','mmbench','gqa','mme','scienceqa']
    methods_ord = ['taps_fixed','taps_adaptive','pyramiddrop','sparsevlm','fastv']
    mlabels = ['TAPS (Fixed)','TAPS (Adaptive)','PyramidDrop','SparseVLM','FastV']
    bl_avg = np.mean([main_res[f'baseline_{b}']['accuracy'] for b in benchmarks])

    drops = []
    for m in methods_ord:
        avg = np.mean([main_res[f'{m}_{b}']['accuracy'] for b in benchmarks])
        drops.append(avg - bl_avg)

    colors = []
    for d in drops:
        if d > -1:   colors.append('#228833')
        elif d > -15: colors.append('#CCBB44')
        else:         colors.append('#EE6677')

    y = np.arange(len(methods_ord))
    for i, (d, c) in enumerate(zip(drops, colors)):
        ax.plot([0, d], [i, i], color=c, linewidth=2, solid_capstyle='round')
        ax.plot(d, i, 'o', color=c, markersize=10, zorder=5,
                markeredgecolor='white', markeredgewidth=1.5)

    ax.set_yticks(y)
    ax.set_yticklabels(mlabels, fontsize=10)
    ax.axvline(0, color=DARK, linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel('Δ Avg Accuracy from Baseline (%)')

    for i, d in enumerate(drops):
        ret = (bl_avg + d) / bl_avg * 100
        ha = 'right' if d < -5 else 'left'
        off = -1.5 if d < -5 else 1.0
        ax.text(d + off, i, f'{d:+.1f}pp  ({ret:.0f}% kept)', fontsize=9,
                va='center', ha=ha, fontweight='bold', color=colors[i])

    ax.text(0.2, -0.6, f'Baseline = {bl_avg:.2f}%  (576 tokens)', fontsize=9,
            color=GRAY, fontstyle='italic')
    ax.set_xlim(-38, 4)
    hgrid(ax, 0.15)

    save(fig, 'fig06_lollipop')


# ============================================================
# Fig 7  Efficiency — bubble chart
# ============================================================
def fig7():
    fig, ax = plt.subplots(figsize=(7, 5))
    bench4 = ['pope','textvqa','mmbench','gqa']
    items = [
        ('baseline',    'Baseline'),
        ('fastv',       'FastV'),
        ('sparsevlm',   'SparseVLM'),
        ('pyramiddrop', 'PyramidDrop'),
        ('taps_fixed',  'TAPS (Fixed)'),
        ('taps_adaptive','TAPS (Adaptive)'),
    ]

    for m, lab in items:
        mk = m.replace('taps_adaptive','taps_adapt').replace('taps_fixed','taps_fixed')
        ck = mk if mk in C else m
        accs = [main_res[f'{m}_{b}']['accuracy'] for b in bench4 if f'{m}_{b}' in main_res]
        toks = [main_res[f'{m}_{b}']['avg_tokens'] for b in bench4 if f'{m}_{b}' in main_res]
        if not accs: continue
        avg_acc = np.mean(accs)
        avg_tok = np.mean(toks)
        lat = efficiency.get(m, {}).get('mean_latency_ms', 200)
        saved = (576 - avg_tok) / 576 * 100
        size = max(saved * 8, 60)

        color = C.get(ck, C.get(m, GRAY))
        marker = MK.get(ck, MK.get(m, 'o'))
        ax.scatter(lat, avg_acc, s=size, c=color, marker=marker,
                   edgecolors='white', linewidth=1.2, zorder=4, alpha=0.9)
        ox = 8; oy = 0
        if m == 'sparsevlm': oy = -2.5
        if m == 'fastv': oy = 2
        if m == 'taps_adaptive': ox = -8; oy = -2
        ha = 'left' if ox > 0 else 'right'
        ax.annotate(f'{lab}\n({avg_acc:.1f}%, {avg_tok:.0f}t)',
                    (lat, avg_acc), textcoords='offset points',
                    xytext=(ox, oy), fontsize=8, color=color,
                    fontweight='bold', ha=ha)

    ax.set_xlabel('Inference Latency (ms)')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_xlim(120, 240)
    ax.set_ylim(28, 76)
    hgrid(ax)

    for sv, lb in [(50,'~50% saved'),(70,'~70% saved')]:
        ax.scatter([], [], s=sv*8, c='gray', alpha=0.3, edgecolors='gray',
                   linewidth=0.8, label=lb)
    ax.legend(loc='lower left', fontsize=8, framealpha=0.9, title='Bubble = token savings',
              title_fontsize=8)
    save(fig, 'fig07_bubble')


# ============================================================
# Fig 8  Ablation heatmap
# ============================================================
def fig8():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    configs = ['full_taps','no_tcp','no_dsg','no_pms','baseline_prune']
    clabels = ['Full TAPS','w/o TCP','w/o DSG','w/o PMS','Naive Prune']
    benches = ['pope','textvqa','mmbench','gqa']
    blabs = ['POPE','TextVQA','MMBench','GQA']

    for pi, kr in enumerate(['kr25','kr50']):
        ax = axes[pi]
        ref = []
        for b in benches:
            k = f"full_taps_{kr}_{b}"
            ref.append(ablation[k]['accuracy'] if k in ablation else 0)

        mat = np.zeros((len(configs), len(benches)))
        abs_mat = np.zeros_like(mat)
        for i, cfg in enumerate(configs):
            for j, b in enumerate(benches):
                k = f"{cfg}_{kr}_{b}"
                val = ablation[k]['accuracy'] if k in ablation else 0
                mat[i,j] = val - ref[j]
                abs_mat[i,j] = val

        im = ax.imshow(mat, cmap='RdYlGn', aspect='auto', vmin=-1.5, vmax=0.8)
        ax.set_xticks(range(len(benches))); ax.set_xticklabels(blabs, fontsize=10)
        ax.set_yticks(range(len(configs))); ax.set_yticklabels(clabels, fontsize=9)

        for i in range(len(configs)):
            for j in range(len(benches)):
                d = mat[i,j]
                a = abs_mat[i,j]
                txt = f'{a:.1f}' if i == 0 else f'{d:+.2f}'
                c = DARK if abs(d) < 0.5 else ('white' if d < -0.8 else DARK)
                ax.text(j, i, txt, ha='center', va='center', fontsize=9,
                        fontweight='bold', color=c)

        krlabel = 'KR = 0.25' if kr == 'kr25' else 'KR = 0.50'
        label(ax, '(a)' if pi == 0 else '(b)')
        ax.set_title(krlabel, fontsize=11, fontstyle='italic', pad=8)

    plt.tight_layout(w_pad=3)
    save(fig, 'fig08_ablation_heatmap')


# ============================================================
# Fig 9  Multi-ratio comparison curves (3 KR × 5 methods)
# ============================================================
def fig9():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    benchmarks = ['pope','textvqa','mmbench']
    btitles = ['POPE','TextVQA','MMBench']
    krs = [0.35, 0.50, 0.65]
    methods = ['fastv','sparsevlm','pyramiddrop','taps_fixed','taps_adaptive']
    cmap_m = {'fastv':C['fastv'],'sparsevlm':C['sparsevlm'],
              'pyramiddrop':C['pyramiddrop'],'taps_fixed':C['taps_fixed'],
              'taps_adaptive':C['taps_adapt']}
    mmap = {'fastv':'v','sparsevlm':'D','pyramiddrop':'^','taps_fixed':'o','taps_adaptive':'P'}
    smap = {'fastv':'FastV','sparsevlm':'SparseVLM','pyramiddrop':'PyramidDrop',
            'taps_fixed':'TAPS (Fixed)','taps_adaptive':'TAPS (Adaptive)'}

    for idx, (bench, title) in enumerate(zip(benchmarks, btitles)):
        ax = axes[idx]
        blk = "baseline@0.50"
        if blk in multi_rat:
            ba = multi_rat[blk]['benchmarks'].get(bench, {}).get('accuracy', None)
            if ba:
                ax.axhspan(ba-0.3, ba+0.3, color=C['baseline'], alpha=0.12)
                ax.axhline(ba, color=C['baseline'], linewidth=1.2, linestyle='--', alpha=0.6)
                if idx == 0:
                    ax.text(0.36, ba+0.8, 'Baseline', fontsize=8, color=C['baseline'])

        for m in methods:
            accs = []; vkrs = []
            for kr in krs:
                k = f"{m}@{kr:.2f}"
                if k in multi_rat and bench in multi_rat[k]['benchmarks']:
                    accs.append(multi_rat[k]['benchmarks'][bench]['accuracy'])
                    vkrs.append(kr)
            if not vkrs: continue
            lw = 2.2 if 'taps' in m else 1.2
            al = 1.0 if 'taps' in m else 0.5
            ax.plot(vkrs, accs, f'-{mmap[m]}', color=cmap_m[m], linewidth=lw,
                    markersize=7 if 'taps' in m else 4, alpha=al,
                    label=smap[m] if idx == 0 else None)
            if 'taps' in m:
                ax.fill_between(vkrs, accs, alpha=0.04, color=cmap_m[m])

        ax.set_xlabel('Keep Ratio')
        if idx == 0: ax.set_ylabel('Accuracy (%)')
        ax.set_xticks(krs)
        ax.set_xticklabels(['35%','50%','65%'])
        label(ax, f'({chr(97+idx)})')
        ax.set_title(title, fontsize=11, fontstyle='italic', pad=6)
        hgrid(ax, 0.2)

    axes[0].legend(fontsize=8, loc='lower right', framealpha=0.95)
    plt.tight_layout()
    save(fig, 'fig09_multiratio_curves')


# ============================================================
# Fig 10  TCP adaptive — waterfall / stacked bar (vertical)
# ============================================================
def fig10():
    fig, ax = plt.subplots(figsize=(8, 5))
    benches = ['pope','mme','gqa','textvqa','mmbench','scienceqa']
    blabs = ['POPE','MME','GQA','TextVQA','MMBench','ScienceQA']

    x = np.arange(len(benches))
    bar_w = 0.55

    ad_toks = []
    pruned_toks = []
    for b in benches:
        ad = main_res.get(f'taps_adaptive_{b}', {}).get('avg_tokens', 288)
        ad_toks.append(ad)
        pruned_toks.append(576 - ad)

    # stacked bars: kept (cyan) + pruned (light gray)
    bars_kept = ax.bar(x, ad_toks, bar_w, color=C['taps_adapt'], alpha=0.85,
                       edgecolor='white', linewidth=0.8, label='Kept Tokens')
    bars_pruned = ax.bar(x, pruned_toks, bar_w, bottom=ad_toks, color='#dddddd',
                         alpha=0.7, edgecolor='white', linewidth=0.8, label='Pruned Tokens')

    # baseline reference
    ax.axhline(576, color=C['baseline'], linewidth=1.5, linestyle='--', alpha=0.6)
    ax.text(5.3, 576 + 8, 'Baseline (576)', fontsize=8.5, color=C['baseline'],
            fontstyle='italic', ha='right')

    # annotate each bar
    for i, (kept, pruned) in enumerate(zip(ad_toks, pruned_toks)):
        pct = kept / 576 * 100
        ax.text(i, kept/2, f'{kept:.0f}', ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
        ax.text(i, kept + pruned/2, f'-{pruned:.0f}', ha='center', va='center',
                fontsize=9, color=GRAY)
        # savings label on top
        bl_acc = main_res.get(f'baseline_{benches[i]}', {}).get('accuracy', 0)
        ad_acc = main_res.get(f'taps_adaptive_{benches[i]}', {}).get('accuracy', 0)
        delta = ad_acc - bl_acc
        sign = '+' if delta >= 0 else ''
        ax.text(i, 576 + 18, f'{100-pct:.0f}% saved\nΔ={sign}{delta:.1f}', ha='center',
                fontsize=7.5, color=DARK, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(blabs, fontsize=10)
    ax.set_ylabel('Visual Tokens')
    ax.set_ylim(0, 640)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.95)
    hgrid(ax, 0.15)
    save(fig, 'fig10_tcp_waterfall')


# ============================================================
# Fig 11  Cross-model — grouped vertical bars (7B vs 13B)
# ============================================================
def fig11():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    benches = ['pope','textvqa','mmbench','scienceqa','mme']
    blabs = ['POPE','TextVQA','MMBench','SciQA','MME']
    x = np.arange(len(benches))
    w = 0.25

    # Panel (a): absolute accuracy on 13B
    ax = axes[0]
    bl_vals = [model_13b['baseline_13b'][b] for b in benches]
    tp_vals = [model_13b['taps_vlm_13b'][b] for b in benches]
    fv_vals = [model_13b['fastv_faithful_13b'][b] for b in benches]

    ax.bar(x - w, bl_vals, w, color=C['baseline'], alpha=0.85, edgecolor='white',
           linewidth=0.8, label='Baseline')
    ax.bar(x, tp_vals, w, color=C['taps_fixed'], alpha=0.85, edgecolor='white',
           linewidth=0.8, label='TAPS-VLM')
    ax.bar(x + w, fv_vals, w, color=C['fastv'], alpha=0.85, edgecolor='white',
           linewidth=0.8, label='FastV')

    ax.set_xticks(x)
    ax.set_xticklabels(blabs, fontsize=10)
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 90)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.95)
    label(ax, '(a)')
    ax.set_title('LLaVA-1.5-13B  Absolute Accuracy', fontsize=11, fontstyle='italic', pad=6)
    hgrid(ax, 0.2)

    # Panel (b): Δ comparison (7B vs 13B for TAPS)
    ax2 = axes[1]
    benchmarks_7b = ['pope','textvqa','mmbench','scienceqa','mme']
    delta_7b = []
    delta_13b = []
    for b in benchmarks_7b:
        bl7 = main_res.get(f'baseline_{b}', {}).get('accuracy', 0)
        tp7 = main_res.get(f'taps_fixed_{b}', {}).get('accuracy', 0)
        delta_7b.append(tp7 - bl7)

        bl13 = model_13b['baseline_13b'].get(b, 0)
        tp13 = model_13b['taps_vlm_13b'].get(b, 0)
        delta_13b.append(tp13 - bl13)

    ax2.bar(x - w/2, delta_7b, w, color=C['taps_fixed'], alpha=0.7, edgecolor='white',
            linewidth=0.8, label='7B (Δ)')
    ax2.bar(x + w/2, delta_13b, w, color=C['taps_adapt'], alpha=0.7, edgecolor='white',
            linewidth=0.8, label='13B (Δ)')

    ax2.axhline(0, color=DARK, linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(blabs, fontsize=10)
    ax2.set_ylabel('Δ Accuracy vs Baseline (%)')
    ax2.legend(fontsize=8, loc='lower right', framealpha=0.95)
    label(ax2, '(b)')
    ax2.set_title('TAPS Performance Drop: 7B vs 13B', fontsize=11, fontstyle='italic', pad=6)
    hgrid(ax2, 0.2)

    plt.tight_layout(w_pad=2.5)
    save(fig, 'fig11_crossmodel_bars')


# ============================================================
# Fig 12  Bootstrap CI — paired bar + error bar (NOT forest plot)
# ============================================================
def fig12():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    benches = ['pope','textvqa','mmbench','gqa']
    blabs = ['POPE','TextVQA','MMBench','GQA']
    methods_plot = ['baseline','taps_fixed','taps_adaptive','pyramiddrop']
    mlabs_plot = ['Baseline','TAPS (Fixed)','TAPS (Adapt.)','PyramidDrop']
    mcols_plot = [C['baseline'], C['taps_fixed'], C['taps_adapt'], C['pyramiddrop']]

    x = np.arange(len(benches))
    n = len(methods_plot)
    w = 0.18
    offsets = [-(n-1)*w/2 + i*w for i in range(n)]

    for mi, (m, mlab) in enumerate(zip(methods_plot, mlabs_plot)):
        accs = []; ci_los = []; ci_his = []
        for bench in benches:
            if bench in bootstrap and 'methods' in bootstrap[bench]:
                mdata = bootstrap[bench]['methods'].get(m, {})
                accs.append(mdata.get('accuracy', 0))
                ci_los.append(mdata.get('accuracy', 0) - mdata.get('ci_low', 0))
                ci_his.append(mdata.get('ci_high', 0) - mdata.get('accuracy', 0))
            else:
                accs.append(0); ci_los.append(0); ci_his.append(0)

        bars = ax.bar(x + offsets[mi], accs, w, color=mcols_plot[mi], alpha=0.85,
                      edgecolor='white', linewidth=0.8, label=mlab)
        # error bars from CI
        ax.errorbar(x + offsets[mi], accs, yerr=[ci_los, ci_his],
                    fmt='none', ecolor=DARK, elinewidth=1, capsize=2.5, capthick=1,
                    alpha=0.6, zorder=6)

    # p-value annotations
    for bi, bench in enumerate(benches):
        if bench not in bootstrap: continue
        comparisons = bootstrap[bench].get('comparisons', {})
        comp = comparisons.get('baseline_vs_taps_fixed', {})
        pv = comp.get('p_value', 1)
        sig = comp.get('significant', False)
        ptxt = f'p={pv:.3f}' if pv >= 0.001 else 'p<.001'
        star = '**' if pv < 0.01 else ('*' if pv < 0.05 else 'ns')
        # place above the bars
        max_acc = max(bootstrap[bench]['methods'][m2]['accuracy']
                      for m2 in methods_plot if m2 in bootstrap[bench].get('methods',{}))
        ax.text(bi, max_acc + 2.5, f'{star}\n{ptxt}', ha='center', va='bottom',
                fontsize=7.5, color='#AA3377' if sig else GRAY, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(blabs, fontsize=11)
    ax.set_ylabel('Accuracy (%)')
    ax.legend(fontsize=8, loc='lower left', framealpha=0.95, ncol=2)
    hgrid(ax, 0.2)
    save(fig, 'fig12_bootstrap_bars')


# ============================================================
# Fig 13  Per-benchmark — method×benchmark heatmap (NOT dot plot)
# ============================================================
def fig13():
    fig, ax = plt.subplots(figsize=(10, 4.5))
    benchmarks = ['pope','textvqa','mmbench','gqa','mme','scienceqa']
    blabs = ['POPE','TextVQA','MMBench','GQA','MME','ScienceQA']
    methods = ['baseline','taps_fixed','taps_adaptive','pyramiddrop','sparsevlm','fastv']
    mlabs = ['Baseline','TAPS (Fixed)','TAPS (Adapt.)','PyramidDrop','SparseVLM','FastV']

    mat = np.zeros((len(methods), len(benchmarks)))
    for i, m in enumerate(methods):
        for j, b in enumerate(benchmarks):
            k = f"{m}_{b}"
            mat[i,j] = main_res[k]['accuracy'] if k in main_res else 0

    # normalize columns for color (relative to baseline)
    bl_row = mat[0, :]
    delta_mat = mat - bl_row[np.newaxis, :]

    im = ax.imshow(delta_mat, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=5)
    ax.set_xticks(range(len(benchmarks)))
    ax.set_xticklabels(blabs, fontsize=11)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(mlabs, fontsize=10)

    # annotate with absolute values
    for i in range(len(methods)):
        for j in range(len(benchmarks)):
            val = mat[i,j]
            delta = delta_mat[i,j]
            c = 'white' if delta < -20 else DARK
            txt = f'{val:.1f}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=9,
                    fontweight='bold', color=c)

    # horizontal separator after baseline
    ax.axhline(y=0.5, color='white', linewidth=2)

    cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label('Δ vs Baseline (%)', fontsize=10)
    cb.ax.tick_params(labelsize=9)

    save(fig, 'fig13_benchmark_heatmap')


# ============================================================
# Fig 14  Pareto front — accuracy vs tokens (smooth curve)
# ============================================================
def fig14():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    benchmarks = ['pope','textvqa','mmbench']
    krs = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    method_info = {
        'taps_fixed':    (C['taps_fixed'], 'o', 'TAPS (Fixed)', '-', 2.2),
        'taps_adaptive': (C['taps_adapt'], 'P', 'TAPS (Adaptive)', '-', 2.2),
    }

    for m, (color, marker, mname, ls, lw) in method_info.items():
        toks_list = []; acc_list = []
        for kr in krs:
            accs_b = []; toks_b = []
            for bench in benchmarks:
                k = f"{m}@{kr:.2f}_{bench}"
                if k in compress_curves:
                    accs_b.append(compress_curves[k]['accuracy'])
                    toks_b.append(compress_curves[k]['avg_tokens'])
            if accs_b:
                toks_list.append(np.mean(toks_b))
                acc_list.append(np.mean(accs_b))

        if len(toks_list) >= 4:
            # sort by tokens
            pairs = sorted(zip(toks_list, acc_list))
            toks_s, acc_s = zip(*pairs)
            x_sm, y_sm = smooth_curve(toks_s, acc_s, 100)
            ax.plot(x_sm, y_sm, ls, color=color, linewidth=lw)
            ax.fill_between(x_sm, y_sm, alpha=0.06, color=color)
            ax.plot(toks_s, acc_s, marker, color=color, markersize=7,
                    markeredgecolor='white', markeredgewidth=1, zorder=5, label=mname)

    # baseline reference
    bl_acc = np.mean([main_res[f'baseline_{b}']['accuracy'] for b in benchmarks])
    ax.axhline(bl_acc, color=C['baseline'], linewidth=1.2, linestyle='--', alpha=0.6)
    ax.text(450, bl_acc + 0.8, f'Baseline ({bl_acc:.1f}%)', fontsize=8.5,
            color=C['baseline'], fontstyle='italic')

    # add comparison methods as single points
    for m, lab in [('fastv','FastV'),('pyramiddrop','PyramidDrop'),('sparsevlm','SparseVLM')]:
        accs_b = []; toks_b = []
        for bench in benchmarks:
            k = f"{m}_{bench}"
            if k in main_res:
                accs_b.append(main_res[k]['accuracy'])
                toks_b.append(main_res[k]['avg_tokens'])
        if accs_b:
            mk = m if m in C else m
            ax.scatter(np.mean(toks_b), np.mean(accs_b), s=80, color=C[mk],
                       marker=MK[mk], edgecolors='white', linewidth=1, zorder=5,
                       label=lab)

    ax.set_xlabel('Average Visual Tokens Used')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_xlim(50, 500)
    ax.set_ylim(30, 78)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.95)
    hgrid(ax, 0.2)
    save(fig, 'fig14_pareto_curves')


# ============================================================
# Fig 15  TAPS advantage diverging lollipop
# ============================================================
def fig15():
    fig, ax = plt.subplots(figsize=(8, 4))
    benchmarks = ['pope','textvqa','mmbench','gqa','mme','scienceqa']
    blabs = ['POPE','TextVQA','MMBench','GQA','MME','ScienceQA']
    competitors = ['fastv','sparsevlm','pyramiddrop']

    y = np.arange(len(benchmarks))
    taps_adv = []
    best_comp_names = []
    for b in benchmarks:
        taps_acc = main_res[f'taps_fixed_{b}']['accuracy']
        best_comp = max(competitors,
                        key=lambda m: main_res.get(f'{m}_{b}',{}).get('accuracy',0))
        best_acc = main_res[f'{best_comp}_{b}']['accuracy']
        taps_adv.append(taps_acc - best_acc)
        best_comp_names.append(SHORT.get(best_comp, best_comp))

    colors = ['#228833' if a > 0 else '#EE6677' for a in taps_adv]

    for i, (a, c) in enumerate(zip(taps_adv, colors)):
        ax.plot([0, a], [i, i], color=c, linewidth=2.5, solid_capstyle='round')
        ax.plot(a, i, 'o', color=c, markersize=10, zorder=5,
                markeredgecolor='white', markeredgewidth=1.5)
        side = 'left' if a > 5 else 'right'
        ha = 'right' if a > 5 else 'left'
        off = -1.5 if a > 5 else 1.0
        ax.text(a + off, i, f'+{a:.1f}pp vs {best_comp_names[i]}',
                fontsize=9, va='center', ha=ha, fontweight='bold', color=c)

    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(blabs, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('TAPS Advantage over Best Competitor (pp)')
    hgrid(ax, 0.15)
    save(fig, 'fig15_advantage_lollipop')


# ============================================================
# RUN ALL
# ============================================================
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  TAPS-VLM — CVPR/NeurIPS Style Figures v4")
    print("="*55)

    figs = [
        (fig1,  "Radar performance profile"),
        (fig2,  "Attention dynamics (4-panel curves)"),
        (fig3,  "Layer accuracy curves (smooth)"),
        (fig4,  "Fair comparison heatmap"),
        (fig5,  "Compression curves (7-point smooth)"),
        (fig6,  "Performance drop lollipop"),
        (fig7,  "Efficiency bubble chart"),
        (fig8,  "Ablation heatmap"),
        (fig9,  "Multi-ratio comparison curves"),
        (fig10, "Adaptive tokens slope"),
        (fig11, "Cross-model dumbbell"),
        (fig12, "Bootstrap forest plot"),
        (fig13, "Per-benchmark dot plots"),
        (fig14, "Pareto front curves"),
        (fig15, "TAPS advantage lollipop"),
    ]

    for i, (fn, desc) in enumerate(figs, 1):
        print(f"\n[{i}/{len(figs)}] {desc}")
        try:
            fn()
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            import traceback; traceback.print_exc()

    n = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.pdf')])
    print(f"\n{'='*55}")
    print(f"  {n} figures → {OUTPUT_DIR}/")
    print("="*55)
