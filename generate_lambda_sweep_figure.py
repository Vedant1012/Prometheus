# generate_lambda_sweep_figure.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

df = pd.read_csv('artifacts/eval_kronos_all.csv')

models_25m = {
    'Pure AIRL\n(λ=0.0)':   'Pure AIRL — ML-25M',
    'Kronos\n(λ=0.25)':     'Kronos λ=0.25 — ML-25M',
    'Kronos Full\n(λ=0.5)': 'Kronos Full — ML-25M',
}

labels = list(models_25m.keys())
rows   = [df[df['model'] == v].iloc[0] for v in models_25m.values()]

ild     = [r['ild']      for r in rows]
ndcg    = [r['ndcg@10']  for r in rows]
hitrate = [r['hit_rate'] for r in rows]

# ── ADD THESE THREE LINES ──
ild_se     = [r['ild_se']   for r in rows]
ndcg_se    = [r['ndcg_se']  for r in rows]
hitrate_se = [r['hit_se']   for r in rows]

x      = np.arange(len(labels))
colors = ['#d62728', '#1f77b4', '#2ca02c']

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle('Effect of Diversity Penalty Strength (λ) — ML-25M', fontsize=13, fontweight='bold')

for ax, vals, errs, ylabel, title in zip(
    axes,
    [ild, ndcg, hitrate],
    [ild_se, ndcg_se, hitrate_se],   # ── ADDED errs HERE ──
    ['ILD', 'NDCG@10', 'Hit Rate'],
    ['Intra-List Diversity (ILD) ↑', 'NDCG@10 ↑', 'Hit Rate ↑']
):
    # ── ADDED yerr=errs, capsize=4 HERE ──
    bars = ax.bar(x, vals, yerr=errs, color=colors, width=0.5,
                  edgecolor='black', linewidth=0.7,
                  capsize=4, error_kw={'linewidth': 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(vals) * 1.25)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals) * 0.02,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    if ylabel == 'ILD':
        y_sig = max(vals) * 1.12
        ax.plot([0, 2], [y_sig, y_sig], color='black', lw=1)
        ax.text(1, y_sig + max(vals) * 0.02, 'p<0.001***',
                ha='center', fontsize=8)

os.makedirs('figures', exist_ok=True)
plt.tight_layout()
plt.savefig('figures/lambda_sweep_ml25m.png', dpi=300, bbox_inches='tight')
print("✅ Saved to figures/lambda_sweep_ml25m.png")
