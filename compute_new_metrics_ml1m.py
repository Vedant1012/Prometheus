#!/usr/bin/env python3
"""
compute_new_metrics_ml1m.py
Compute Serendipity@10 for MovieLens 1M purely.
"""

import pandas as pd
import numpy as np
from collections import Counter
import sys, os
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.abspath("src"))
from environments.slate_env_ml1m import SlateRecSimEnvironmentML1M

print("="*70)
print("  COMPUTING SERENDIPITY — MOVIELENS 1M")
print("="*70)

# 1. Load Data
# We use the explicit ML1M environment
env = SlateRecSimEnvironmentML1M()
train_df = env.train_df
test_user_likes = env.test_user_likes
n_users = len(env.valid_user_ids)

# 2. Compute Item Popularities
train_pos = train_df[train_df['rating'] >= 4.0]
item_counts = Counter(train_pos['movieId'].tolist())
n_train_users = train_df['userId'].nunique()  # Bounding pop
item_pop = {item: min(count / n_train_users, 0.999) for item, count in item_counts.items()}
min_pop = min(item_pop.values()) if item_pop else 1e-6

# 3. Load Slates
# We only want to look at the ML-1M models (this avoids cross-contamination)
slates_df = pd.read_csv("artifacts/per_episode_slates_fullpop.csv")
slates_df = slates_df[slates_df['model'].str.contains("ML-1M|ML1M", na=False)]
print(f"  ML-1M models found: {slates_df['model'].unique().tolist()}")

def parse_slate(slate_str):
    if pd.isna(slate_str): return []
    return [int(x) for x in str(slate_str).split("|") if x.strip()]

slates_df['slate_ids'] = slates_df['slate'].apply(parse_slate)

# 4. Compute Metrics
def serendipity_at_k(slate_ids, positives_set, pop_dict):
    scores = []
    for item in slate_ids:
        rel  = 1.0 if item in positives_set else 0.0
        pop  = pop_dict.get(item, 1e-6)
        scores.append(rel * (1.0 - pop))
    return float(np.mean(scores))

def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)
        scores.append(-np.log2(pop + 1e-10))
    return float(np.mean(scores))

print(f"Loaded {len(slates_df):,} slates.")
episode_results = []
for idx, row in slates_df.iterrows():
    user_id = row['userId']
    model_name = row['model']
    slate_ids = row['slate_ids']
    positives = test_user_likes.get(user_id, set())

    episode_results.append({
        'model': model_name,
        'userId': user_id,
        'serendipity@10': serendipity_at_k(slate_ids, positives, item_pop),
        'novelty@10': novelty_at_k(slate_ids, item_pop, min_pop),
        'avg_hits': sum(1 for item in slate_ids if item in positives) / 10.0
    })

episode_df = pd.DataFrame(episode_results)

# 5. Aggregate
kronos_names = [m for m in episode_df['model'].unique() if "Kronos Full" in m]
KRONOS_LABEL = kronos_names[0] if kronos_names else None

if KRONOS_LABEL:
    kronos_ser = episode_df[episode_df['model'] == KRONOS_LABEL]['serendipity@10'].values
else:
    kronos_ser = []

aggregated = []
for model_name, group in episode_df.groupby('model'):
    ser_vals = group['serendipity@10'].values
    nov_vals = group['novelty@10'].values
    hit_vals = group['avg_hits'].values

    row = {
        'model': model_name,
        'serendipity@10': round(float(np.mean(ser_vals)), 4),
        'novelty@10': round(float(np.mean(nov_vals)), 4),
        'avg_hits': round(float(np.mean(hit_vals)), 4),
    }

    if KRONOS_LABEL and model_name != KRONOS_LABEL and len(kronos_ser) == len(ser_vals):
        _, p_ser = scipy_stats.wilcoxon(kronos_ser, ser_vals)
        n_comps = len(episode_df['model'].unique()) - 1
        row['p(Seren)'] = round(min(p_ser * n_comps, 1.0), 4)
    else:
        row['p(Seren)'] = " (ref)" if model_name == KRONOS_LABEL else "N/A"

    aggregated.append(row)

agg_df = pd.DataFrame(aggregated).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models_ml1m.csv", index=False)

print("\n" + "="*70)
print("  PRECISION-NORMALIZED SERENDIPITY — MOVIELENS 1M")
print("="*70)
print(f"{'Model':<35} {'Seren@10':>10} {'Avg Hits':>10} {'Nov@10':>10} {'p(Seren)':>10}")
print("-" * 70)
for _, r in agg_df.iterrows():
    p_val = r['p(Seren)']
    print(f"{r['model']:<35} {r['serendipity@10']:>10.4f} {r['avg_hits']:>10.4f} {r['novelty@10']:>10.4f} {str(p_val)[:10]:>10}")
print("="*70)
