#!/usr/bin/env python3
"""
compute_new_metrics_ml25m.py
Compute Serendipity@10 for MovieLens 25M directly parsing datasets to avoid environment clash.
"""

import pandas as pd
import numpy as np
from collections import Counter
import sys, os
from scipy import stats as scipy_stats

print("="*70)
print("  COMPUTING SERENDIPITY — MOVIELENS 25M")
print("="*70)

# 1. Load Data
ML25M_TRAIN = "data/processed/train_df.csv"   # Confirmed 1.4GB ML-25M file
ML25M_TEST  = "data/processed/test_df.csv"    # Confirmed 368MB ML-25M file

print("Loading ML-25M data sets...")
train_df = pd.read_csv(ML25M_TRAIN)
test_df  = pd.read_csv(ML25M_TEST)

# 2. Compute Item Popularities
print("Computing absolute item popularities...")
train_pos = train_df[train_df['rating'] >= 4.0]
item_counts = Counter(train_pos['movieId'].tolist())
n_train_users = train_df['userId'].nunique()   # ML-25M users ~162k
item_pop = {item: min(count / n_train_users, 0.999) for item, count in item_counts.items()}
min_pop = min(item_pop.values()) if item_pop else 1e-6

print(f"  ML-25M train users: {n_train_users:,}")
print(f"  Pop range: [{min_pop:.6f}, {max(item_pop.values()):.4f}]")

# Build test_user_likes from ML-25M test data
print("Building test user likes ground-truth map...")
test_user_likes = {}
for uid, group in test_df[test_df['rating'] >= 4.0].groupby('userId'):
    test_user_likes[uid] = set(group['movieId'].tolist())

print(f"  ML-25M test users with likes: {len(test_user_likes):,}")

# 3. Load Slates
# We only want to look at the ML-25M models to avoid cross-contamination
print("Loading slates...")
slates_df_full = pd.read_csv("artifacts/per_episode_slates_fullpop.csv")
slates_df = slates_df_full[slates_df_full['model'].str.contains("ML-25M|ML25M", na=False)]

# Also check for SASRec
sasrec_path = "artifacts/per_episode_slates_sasrec_ml25m.csv"
if os.path.exists(sasrec_path):
    sas_df = pd.read_csv(sasrec_path)
    slates_df = slates_df[~slates_df['model'].str.contains("SASRec", na=False)]
    slates_df = pd.concat([slates_df, sas_df], ignore_index=True)
else:
    print(f"  ⚠️ Could not find SASRec slates at {sasrec_path}")

print(f"  ML-25M models found: {slates_df['model'].unique().tolist()}")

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

print(f"Loaded {len(slates_df):,} target slates.")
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
agg_df.to_csv("artifacts/new_metrics_all_models_ml25m.csv", index=False)

print("\n" + "="*70)
print("  PRECISION-NORMALIZED SERENDIPITY — MOVIELENS 25M")
print("="*70)
print(f"{'Model':<35} {'Seren@10':>10} {'Avg Hits':>10} {'Nov@10':>10} {'p(Seren)':>10}")
print("-" * 70)
for _, r in agg_df.iterrows():
    p_val = r['p(Seren)']
    print(f"{r['model']:<35} {r['serendipity@10']:>10.4f} {r['avg_hits']:>10.4f} {r['novelty@10']:>10.4f} {str(p_val)[:10]:>10}")
print("="*70)
