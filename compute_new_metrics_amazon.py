#!/usr/bin/env python3
"""
compute_new_metrics_amazon.py — Precision-normalized Serendipity + Novelty for Amazon.

Adapted from compute_new_metrics_pdpp.py (MovieLens).
Reference: Vargas & Castells (RecSys 2011), Eq. 4

Input:  artifacts/per_episode_slates_amazon_fullpop.csv  (from evaluate_amazon_fullpop.py)
Output: artifacts/per_episode_new_metrics_amazon.csv     (per-episode)
        artifacts/new_metrics_all_models_amazon.csv      (aggregated + significance)
"""

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import sys, os

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_amazon import AmazonSlateRecSimEnvironment

# ══════════════════════════════════════════════════════════════════════════════
# SETUP
# ══════════════════════════════════════════════════════════════════════════════
print("Loading Amazon environment...")
env             = AmazonSlateRecSimEnvironment()
train_df        = env.train_df
test_user_likes = env.test_user_likes   # {userId: set(itemId)}

# ── Popularity ────────────────────────────────────────────────────────────────
# Amazon train_df is ALREADY filtered to rating >= 4.0 (done in prepare_amazon_data.py),
# so every interaction is a positive signal. Popularity = fraction of users who rated item.
print("Computing item popularities...")
n_total_users = train_df['userId'].nunique()
item_pop      = (train_df.groupby('itemId')['userId']
                          .nunique()
                          .div(n_total_users)
                          .to_dict())
min_pop = min(item_pop.values())
assert max(item_pop.values()) <= 1.0, "Popularity > 1.0"
print(f"  ✅ Pop range: [{min_pop:.6f}, {max(item_pop.values()):.4f}]")
print(f"  Items with pop data: {len(item_pop):,}")

# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def serendipity_precision_normalized(slate_ids, positives_set, pop_dict, min_pop_floor):
    """
    Seren@K = mean(1 - pop(i)) over items that are HITS only.
    Returns 0.0 if no hits — prevents models from gaming serendipity
    via low-pop irrelevant items.

    Reference: Vargas & Castells (RecSys 2011), Eq. 4
    """
    hit_scores = []
    for item in slate_ids:
        if item in positives_set:
            pop = pop_dict.get(item, min_pop_floor)
            hit_scores.append(1.0 - pop)
    return float(np.mean(hit_scores)) if hit_scores else 0.0


def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    """Mean Self-Information: -log2(pop(i)) averaged over slate."""
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)
        scores.append(-np.log2(pop + 1e-10))
    return float(np.mean(scores))


# ══════════════════════════════════════════════════════════════════════════════
# LOAD AND PARSE SLATES
# ══════════════════════════════════════════════════════════════════════════════
SLATE_CSV = "artifacts/per_episode_slates_amazon_fullpop.csv"
if not os.path.exists(SLATE_CSV):
    # Fallback to sampled version if fullpop hasn't been run yet
    SLATE_CSV = "artifacts/per_episode_slates_amazon.csv"
    print(f"  ⚠️  Fullpop slates not found, falling back to {SLATE_CSV}")

print(f"\nLoading slates from {SLATE_CSV}...")
slates_df = pd.read_csv(SLATE_CSV)

# Amazon item IDs are ASIN strings — parse as strings (NOT int)
slates_df['slate_ids'] = slates_df['slate'].apply(
    lambda s: [x.strip() for x in str(s).split("|") if x.strip()]
)
print(f"  {len(slates_df):,} episodes, {slates_df['model'].nunique()} models")
print(f"  Models: {sorted(slates_df['model'].unique())}")

# ══════════════════════════════════════════════════════════════════════════════
# PER-EPISODE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════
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
ep_df.to_csv("artifacts/per_episode_new_metrics_amazon.csv", index=False)
print(f"  ✅ Per-episode metrics → artifacts/per_episode_new_metrics_amazon.csv")

# ── Sanity check ──────────────────────────────────────────────────────────────
for label in ep_df['model'].unique():
    grp = ep_df[ep_df['model'] == label]
    print(f"  {label:<40} "
          f"avg_hits={grp['n_hits'].mean():.3f}  "
          f"seren={grp['serendipity@10'].mean():.4f}  "
          f"novel={grp['novelty@10'].mean():.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATE + SIGNIFICANCE TESTS
# ══════════════════════════════════════════════════════════════════════════════
# Find Kronos Full as the reference model
KRONOS_LABEL = next(
    (l for l in ep_df['model'].unique()
     if 'kronos' in l.lower() and ('full' in l.lower() or '0.5' in l.lower())),
    None
)
print(f"\n  Kronos reference label: '{KRONOS_LABEL}'")
if KRONOS_LABEL is None:
    print(f"  ⚠️  Available labels: {sorted(ep_df['model'].unique())}")

kronos_ser = ep_df[ep_df['model'] == KRONOS_LABEL]['serendipity@10'].values if KRONOS_LABEL else np.array([])
kronos_nov = ep_df[ep_df['model'] == KRONOS_LABEL]['novelty@10'].values if KRONOS_LABEL else np.array([])
n_models   = ep_df['model'].nunique()

agg = []
for model_name, grp in ep_df.groupby('model'):
    ser = grp['serendipity@10'].values
    nov = grp['novelty@10'].values

    r = {
        'model':          model_name,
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
            r['p_nov_bonf'] = "err"
    else:
        r['p_ser_bonf'] = "N/A"
        r['p_nov_bonf'] = "N/A"

    agg.append(r)

agg_df = pd.DataFrame(agg).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models_amazon.csv", index=False)

# ── Print final table ─────────────────────────────────────────────────────────
print("\n" + "=" * 95)
print("  PRECISION-NORMALIZED SERENDIPITY — AMAZON CDs & VINYL (Vargas & Castells 2011)")
print("=" * 95)
print(f"  {'Model':<40} {'Seren@10':>9} {'Avg Hits':>9} {'Nov@10':>8} {'p(Ser)':>10}")
print("-" * 95)
for _, r in agg_df.iterrows():
    is_ref = (r['model'] == KRONOS_LABEL)
    p_str  = r.get('p_ser_bonf', 'N/A')
    marker = " ←" if is_ref else ""
    print(f"  {r['model']:<40} "
          f"{r['serendipity@10']:>9.4f} "
          f"{r['avg_hits']:>9.3f} "
          f"{r['novelty@10']:>8.3f} "
          f"{str(p_str)[:10]:>10}{marker}")
print("=" * 95)
print("\nExpected story:")
print("  Kronos Full: meaningful hits + non-popular items → serendipity > DQN/MMR/DPP")
print("  DQN:         hits from popular items only → low serendipity despite accuracy")
print("  Pure AIRL:   few hits → serendipity ≈ 0 despite wide catalog coverage")
print("\n✅ Saved to artifacts/new_metrics_all_models_amazon.csv")
