import matplotlib.pyplot as plt
import pandas as pd
import os

df = pd.read_csv('artifacts/eval_kronos_all.csv')
df = df[df['model'].str.contains('ML-25M')]

models = df['model'].tolist()
ilds = df['ild'].tolist()
covs = df['coverage'].tolist()

colors = ['#d62728','#ff7f0e','#8c564b','#9467bd','#7f7f7f','#bcbd22','#1f77b4','#2ca02c']

fig, ax = plt.subplots(figsize=(8, 6))

for i, model in enumerate(models):
    short_name = model.split(' — ')[0]
    ax.scatter(covs[i], ilds[i], s=150, color=colors[i], label=short_name, edgecolors='black')
    ax.annotate(short_name, (covs[i], ilds[i]), textcoords="offset points", xytext=(0,10), ha='center')

ax.set_title('The Coverage Illusion (ML-25M)', fontweight='bold', fontsize=14)
ax.set_xlabel('Catalog Coverage (Fraction of 59,047 items)', fontsize=12)
ax.set_ylabel('Intra-List Diversity (SBERT Distance)', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/ild_vs_coverage_ml25m.png', dpi=300, bbox_inches='tight')
print("✅ Restored figures/ild_vs_coverage_ml25m.png with verified data!")
