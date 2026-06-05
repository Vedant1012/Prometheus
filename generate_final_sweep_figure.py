#!/usr/bin/env python3
"""
generate_final_sweep_figure.py — Camera-ready Figure 1:
Side-by-side λ sweep for ML-25M (dense) vs ML-1M (sparse).
5 data points each: λ ∈ {0, 0.10, 0.25, 0.50, 0.75}
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

# ── DATA FROM FINAL EVALUATION (1000 episodes, seed=42) ──────────────────────

lambdas = [0.00, 0.10, 0.25, 0.50, 0.75]

# ML-25M (Dense Catalog)
ndcg_25m = [0.0329, 0.0543, 0.0570, 0.0551, 0.0571]
ild_25m  = [0.2389, 0.3983, 0.3975, 0.4237, 0.4147]

# ML-1M (Sparse Catalog)
ndcg_1m  = [0.0197, 0.0219, 0.0212, 0.0203, 0.0199]
ild_1m   = [0.6325, 0.6333, 0.6321, 0.6337, 0.6328]

# ── FIGURE ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
fig.suptitle('Effect of Diversity Penalty λ on Recommendation Quality',
             fontsize=14, fontweight='bold', y=0.98)

marker_25m = 'o'
marker_1m  = 's'
color_ndcg = '#1f77b4'
color_ild  = '#d62728'
ms = 8
lw = 2.2

# ── Panel (a): NDCG@10 — ML-25M ──────────────────────────────────────────────
ax = axes[0, 0]
ax.plot(lambdas, ndcg_25m, marker=marker_25m, color=color_ndcg,
        ms=ms, lw=lw, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
for x, y in zip(lambdas, ndcg_25m):
    ax.annotate(f'{y:.4f}', (x, y), textcoords='offset points',
                xytext=(0, 10), ha='center', fontsize=8, fontweight='bold')
ax.set_ylabel('NDCG@10', fontsize=11, fontweight='bold')
ax.set_title('(a) ML-25M — NDCG@10', fontsize=11)
ax.set_ylim(0.025, 0.065)

# ── Panel (b): ILD — ML-25M ──────────────────────────────────────────────────
ax = axes[0, 1]
ax.plot(lambdas, ild_25m, marker=marker_25m, color=color_ild,
        ms=ms, lw=lw, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
for x, y in zip(lambdas, ild_25m):
    ax.annotate(f'{y:.4f}', (x, y), textcoords='offset points',
                xytext=(0, 10), ha='center', fontsize=8, fontweight='bold')
ax.set_ylabel('ILD (Diversity)', fontsize=11, fontweight='bold')
ax.set_title('(b) ML-25M — Intra-List Diversity', fontsize=11)
ax.set_ylim(0.20, 0.48)

# ── Panel (c): NDCG@10 — ML-1M ───────────────────────────────────────────────
ax = axes[1, 0]
ax.plot(lambdas, ndcg_1m, marker=marker_1m, color=color_ndcg,
        ms=ms, lw=lw, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
for x, y in zip(lambdas, ndcg_1m):
    ax.annotate(f'{y:.4f}', (x, y), textcoords='offset points',
                xytext=(0, 10), ha='center', fontsize=8, fontweight='bold')
ax.set_ylabel('NDCG@10', fontsize=11, fontweight='bold')
ax.set_title('(c) ML-1M — NDCG@10', fontsize=11)
ax.set_xlabel('Diversity Penalty λ', fontsize=11, fontweight='bold')
ax.set_ylim(0.015, 0.028)

# ── Panel (d): ILD — ML-1M ───────────────────────────────────────────────────
ax = axes[1, 1]
ax.plot(lambdas, ild_1m, marker=marker_1m, color=color_ild,
        ms=ms, lw=lw, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
for x, y in zip(lambdas, ild_1m):
    ax.annotate(f'{y:.4f}', (x, y), textcoords='offset points',
                xytext=(0, 10), ha='center', fontsize=8, fontweight='bold')
ax.set_ylabel('ILD (Diversity)', fontsize=11, fontweight='bold')
ax.set_title('(d) ML-1M — Intra-List Diversity', fontsize=11)
ax.set_xlabel('Diversity Penalty λ', fontsize=11, fontweight='bold')
ax.set_ylim(0.625, 0.640)

# ── Shared x-axis ────────────────────────────────────────────────────────────
for ax in axes.flat:
    ax.set_xticks(lambdas)
    ax.set_xticklabels(['0.00', '0.10', '0.25', '0.50', '0.75'])

# ── Annotations ──────────────────────────────────────────────────────────────
# ML-25M row: add text box highlighting the density-dependent finding
axes[0, 0].text(0.50, 0.033, 'NDCG stable across\n$\\lambda \\in [0.10, 0.75]$',
                fontsize=8, fontstyle='italic', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                          edgecolor='gray', alpha=0.8))

# ML-1M row: add text box highlighting inertness
axes[1, 0].text(0.50, 0.016, 'λ is inert on sparse data:\nall values within ±0.002',
                fontsize=8, fontstyle='italic', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                          edgecolor='gray', alpha=0.8))

os.makedirs('figures', exist_ok=True)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('figures/final_lambda_sweep_side_by_side.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/final_lambda_sweep_side_by_side.pdf', bbox_inches='tight')
print("✅ Saved to figures/final_lambda_sweep_side_by_side.png")
print("✅ Saved to figures/final_lambda_sweep_side_by_side.pdf")
