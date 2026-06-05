#!/usr/bin/env python3
"""
compute_new_metrics_yelp.py — Precision-normalized Serendipity + Novelty for Yelp.

Adapted from compute_new_metrics_amazon.py.
Reference: Vargas & Castells (RecSys 2011), Eq. 4

Input:  artifacts/per_episode_slates_yelp_fullpop.csv
Output: artifacts/per_episode_new_metrics_yelp.csv
        artifacts/new_metrics_all_models_yelp.csv
"""

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import sys, os

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment

print("Loading Yelp environment...")
env             = YelpSlateRecSimEnvironment()
train_df        = env.train_df
test_user_likes = env.test_user_likes

print("Computing item popularities...")
train_pos     = train_df[train_df['rating'] >= 4.0]
n_total_users = train_pos['userId'].nunique()
item_pop      = (train_pos.groupby('itemId')['userId']
                          .nunique()
                          .div(n_total_users)
                          .to_dict())
min_pop = min(item_pop.values())
assert max(item_pop.values()) <= 1.0, "Popularity > 1.0"
print(f"  ✅ Pop range: [{min_pop:.6f}, {max(item_pop.values()):.4f}]")

def serendipity_precision_normalized(slate_ids, positives_set, pop_dict, min_pop_floor):
    hit_scores = []
    for item in slate_ids:
        if item in positives_set:
            pop = pop_dict.get(item, min_pop_floor)
            hit_scores.append(1.0 - pop)
    return float(np.mean(hit_scores)) if hit_scores else 0.0

def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)
        scores.append(-np.log2(pop + 1e-10))
    return float(np.mean(scores))

SLATE_CSV = "artifacts/per_episode_slates_yelp_fullpop.csv"
if not os.path.exists(SLATE_CSV):
    SLATE_CSV = "artifacts/per_episode_slates_yelp.csv"
    print(f"  ⚠️  Fullpop not found, using {SLATE_CSV}")

print(f"\nLoading slates from {SLATE_CSV}...")
slates_df = pd.read_csv(SLATE_CSV)

# Yelp business IDs are strings — parse as strings
slates_df['slate_ids'] = slates_df['slate'].apply(
    lambda s: [x.strip() for x in str(s).split("|") if x.strip()]
)
print(f"  {len(slates_df):,} episodes, {slates_df['model'].nunique()} models")

print("\nComputing per-episode serendipity and novelty...")
rows = []
for _, row in slates_df.iterrows():
    uid       = row['userId']
    model     = row['model']
    slate_ids = row['slate_ids']
    positives = test_user_likes.get(uid, set())

    rows.append({
        'model':          model,
        'userId':         uid,
        'serendipity@10': serendipity_precision_normalized(
                              slate_ids, positives, item_pop, min_pop),
        'novelty@10':     novelty_at_k(slate_ids, item_pop, min_pop),
        'n_hits':         sum(1 for i in slate_ids if i in positives),
    })

ep_df = pd.DataFrame(rows)
ep_df.to_csv("artifacts/per_episode_new_metrics_yelp.csv", index=False)
print(f"  ✅ Per-episode → artifacts/per_episode_new_metrics_yelp.csv")

for label in ep_df['model'].unique():
    grp = ep_df[ep_df['model'] == label]
    print(f"  {label:<40} avg_hits={grp['n_hits'].mean():.3f}  "
          f"seren={grp['serendipity@10'].mean():.4f}  novel={grp['novelty@10'].mean():.3f}")

KRONOS_LABEL = next(
    (l for l in ep_df['model'].unique()
     if 'kronos' in l.lower() and ('full' in l.lower() or '0.5' in l.lower())),
    None
)
print(f"\n  Kronos reference: '{KRONOS_LABEL}'")

kronos_ser = ep_df[ep_df['model'] == KRONOS_LABEL]['serendipity@10'].values if KRONOS_LABEL else np.array([])
kronos_nov = ep_df[ep_df['model'] == KRONOS_LABEL]['novelty@10'].values if KRONOS_LABEL else np.array([])
n_models   = ep_df['model'].nunique()

agg = []
for model_name, grp in ep_df.groupby('model'):
    ser = grp['serendipity@10'].values
    nov = grp['novelty@10'].values
    r = {
        'model': model_name,
        'serendipity@10': round(float(np.mean(ser)), 4),
        'serendipity_se': round(float(scipy_stats.sem(ser)), 5),
        'novelty@10':     round(float(np.mean(nov)), 3),
        'novelty_se':     round(float(scipy_stats.sem(nov)), 3),
        'avg_hits':       round(float(grp['n_hits'].mean()), 3),
        'n_episodes':     len(ser),
    }
    if model_name == KRONOS_LABEL:
        r['p_ser_bonf'] = " (ref)"
    elif KRONOS_LABEL and len(ser) == len(kronos_ser):
        try:
            _, p_ser = scipy_stats.wilcoxon(kronos_ser, ser)
            _, p_nov = scipy_stats.wilcoxon(kronos_nov, nov)
            r['p_ser_bonf'] = round(min(p_ser * (n_models - 1), 1.0), 4)
            r['p_nov_bonf'] = round(min(p_nov * (n_models - 1), 1.0), 4)
        except Exception:
            r['p_ser_bonf'] = "err"
    else:
        r['p_ser_bonf'] = "N/A"
    agg.append(r)

agg_df = pd.DataFrame(agg).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models_yelp.csv", index=False)

print("\n" + "=" * 95)
print("  PRECISION-NORMALIZED SERENDIPITY — YELP (Vargas & Castells 2011)")
print("=" * 95)
print(f"  {'Model':<40} {'Seren@10':>9} {'Avg Hits':>9} {'Nov@10':>8} {'p(Ser)':>10}")
print("-" * 95)
for _, r in agg_df.iterrows():
    is_ref = (r['model'] == KRONOS_LABEL)
    p_str  = r.get('p_ser_bonf', 'N/A')
    marker = " ←" if is_ref else ""
    print(f"  {r['model']:<40} {r['serendipity@10']:>9.4f} "
          f"{r['avg_hits']:>9.3f} {r['novelty@10']:>8.3f} "
          f"{str(p_str)[:10]:>10}{marker}")
print("=" * 95)
print("\n✅ Saved to artifacts/new_metrics_all_models_yelp.csv")
