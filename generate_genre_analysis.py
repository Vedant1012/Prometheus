# generate_genre_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

movies   = pd.read_csv('artifacts/movies.csv')
slates   = pd.read_csv('artifacts/per_episode_slates_all.csv')

# Build movieId → genre set lookup
genre_map = {}
for _, row in movies.iterrows():
    genre_map[row['movieId']] = set(row['genres'].split('|')) if pd.notna(row['genres']) else set()

# Filter ML-25M only
slates_25m = slates[slates['model'].str.contains('ML-25M')]

models_order = [
    'Pure AIRL — ML-25M', 'DQN — ML-25M', 'BC Baseline — ML-25M',
    'Naive RL — ML-25M', 'MMR (λ=0.5) — ML-25M', 'DPP (θ=0.5) — ML-25M',
    'Kronos λ=0.25 — ML-25M', 'Kronos Full — ML-25M',
]
labels = ['Pure AIRL', 'DQN', 'BC', 'Naive RL', 'MMR', 'DPP', 'Kronos\nλ=0.25', 'Kronos\nλ=0.5']
colors = ['#d62728','#ff7f0e','#8c564b','#9467bd','#7f7f7f','#bcbd22','#1f77b4','#2ca02c']

multi_genre_pct = []   # % slates with ≥3 distinct genres
top_genre_conc  = []   # avg % of slate dominated by top genre

for model in models_order:
    df = slates_25m[slates_25m['model'] == model]
    mg, tg = [], []
    for _, row in df.iterrows():
        movie_ids = [int(x) for x in str(row['slate']).split('|')]
        all_genres = [genre_map.get(mid, set()) for mid in movie_ids]
        unique_genres = set().union(*all_genres)
        mg.append(1.0 if len(unique_genres) >= 5 else 0.0)
        # top genre concentration
        genre_counts = {}
        for gset in all_genres:
            for g in gset:
                genre_counts[g] = genre_counts.get(g, 0) + 1
        if genre_counts:
            top_count = max(genre_counts.values())
            tg.append(top_count / len(movie_ids))
        else:
            tg.append(0.0)
    multi_genre_pct.append(np.mean(mg) * 100)
    top_genre_conc.append(np.mean(tg) * 100)

x = np.arange(len(labels))
os.makedirs('figures', exist_ok=True)

for vals, ylabel, title, fname in [
    (top_genre_conc,  '% Slate Items', 'Top Genre Concentration ↓ (lower = more diverse)', 'genre_concentration_ml25m.png'),
]:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_title(title, fontsize=12, fontweight='bold')
    bars = ax.bar(x, vals, color=colors, width=0.6, edgecolor='black', linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, max(vals) * 1.22)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.01,
                f'{val:.1f}%', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'figures/{fname}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved figures/{fname}")
