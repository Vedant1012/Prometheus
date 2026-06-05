#!/usr/bin/env python3
"""
generate_lambda_sweep_yelp_figure.py — Pareto frontier: ILD vs NDCG as λ varies.

Input:  artifacts/eval_yelp_lambda_sweep.csv
Output: figures/lambda_sweep_yelp.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Helvetica', 'DejaVu Sans']

df = pd.read_csv('artifacts/eval_yelp_lambda_sweep.csv')

labels   = df['model'].tolist()
ndcg     = df['ndcg@10'].tolist()
ild_vals = df['ild'].tolist()
hitrate  = df['hit_rate'].tolist()
ndcg_se  = df['ndcg_se'].tolist()
ild_se   = df['ild_se'].tolist()
hit_se   = df['hit_se'].tolist()

# Color gradient: red(λ=0) → blue(λ=0.5) → purple(λ=0.75)
colors = ['#d62728', '#e07020', '#1f77b4', '#2ca02c', '#9467bd']
colors = colors[:len(labels)]

x = np.arange(len(labels))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle('Effect of Diversity Penalty Strength (λ) — Yelp',
             fontsize=14, fontweight='bold', y=1.02)

# ── Panel 1: ILD ──────────────────────────────────────────────────────────
ax = axes[0]
bars = ax.bar(x, ild_vals, yerr=ild_se, color=colors, width=0.55,
              edgecolor='black', linewidth=0.7, capsize=4,
              error_kw={'linewidth': 1.2})
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha='right')
ax.set_ylabel('ILD', fontsize=11)
ax.set_title('Intra-List Diversity (ILD) ↑', fontsize=11)
ax.set_ylim(0, max(ild_vals) * 1.25)
for bar, val in zip(bars, ild_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(ild_vals) * 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# ── Panel 2: NDCG ──────────────────────────────────────────────────────────
ax = axes[1]
bars = ax.bar(x, ndcg, yerr=ndcg_se, color=colors, width=0.55,
              edgecolor='black', linewidth=0.7, capsize=4,
              error_kw={'linewidth': 1.2})
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha='right')
ax.set_ylabel('NDCG@10', fontsize=11)
ax.set_title('NDCG@10 ↑', fontsize=11)
ax.set_ylim(0, max(ndcg) * 1.25)
for bar, val in zip(bars, ndcg):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(ndcg) * 0.02,
            f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# ── Panel 3: Hit Rate ─────────────────────────────────────────────────────
ax = axes[2]
bars = ax.bar(x, hitrate, yerr=hit_se, color=colors, width=0.55,
              edgecolor='black', linewidth=0.7, capsize=4,
              error_kw={'linewidth': 1.2})
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha='right')
ax.set_ylabel('Hit Rate', fontsize=11)
ax.set_title('Hit Rate ↑', fontsize=11)
ax.set_ylim(0, max(hitrate) * 1.25)
for bar, val in zip(bars, hitrate):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(hitrate) * 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

os.makedirs('figures', exist_ok=True)
plt.tight_layout()
plt.savefig('figures/lambda_sweep_yelp.png', dpi=300, bbox_inches='tight')
print("✅ Saved to figures/lambda_sweep_yelp.png")
