# generate_full_results_figure.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

df = pd.read_csv('artifacts/eval_kronos_all.csv')

models_order = [
    'Pure AIRL — ML-25M',
    'DQN — ML-25M',
    'BC Baseline — ML-25M',
    'Naive RL — ML-25M',
    'MMR (λ=0.5) — ML-25M',
    'DPP (θ=0.5) — ML-25M',
    'Kronos λ=0.25 — ML-25M',
    'Kronos Full — ML-25M',
]

labels = ['Pure AIRL', 'DQN', 'BC', 'Naive RL', 'MMR', 'DPP', 'Kronos\nλ=0.25', 'Kronos\nλ=0.5']
rows   = [df[df['model'] == m].iloc[0] for m in models_order]
colors = ['#d62728','#ff7f0e','#8c564b','#9467bd','#7f7f7f','#bcbd22','#1f77b4','#2ca02c']
x      = np.arange(len(labels))

os.makedirs('artifacts/figures', exist_ok=True)

metrics = [
    ('ild',      'ild_se',      'ILD',      'Intra-List Diversity (ILD) ↑', 'ild_ml25m.png'),
    ('ndcg@10',  'ndcg_se',     'NDCG@10',  'NDCG@10 ↑',                   'ndcg_ml25m.png'),
    ('coverage', None,          'Coverage', 'Catalog Coverage ↑',           'coverage_ml25m.png'),
]

for col, se_col, ylabel, title, fname in metrics:
    vals = [r[col] for r in rows]
    errs = [r[se_col] for r in rows] if se_col else None

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_title(title, fontsize=12, fontweight='bold')
    bars = ax.bar(x, vals, yerr=errs, color=colors, width=0.6,
                  edgecolor='black', linewidth=0.7,
                  capsize=3, error_kw={'linewidth': 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, max(vals) * 1.22)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals) * 0.01,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = f'figures/{fname}'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved {path}")
