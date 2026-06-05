# compute_new_metrics.py
# Phase 1: Add Serendipity@10 and Novelty@10 to all models
# Uses: artifacts/per_episode_slates_all.csv (existing)
# Uses: env.train_df for popularity computation
# Uses: env.test_user_likes for relevance
# Output: artifacts/new_metrics_all_models.csv

import pandas as pd
import numpy as np
from collections import Counter
import sys, os

# ── Add your src path so imports work ─────────────────────────────────────────
sys.path.insert(0, os.path.abspath("src"))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Load environment (read-only — just need train_df and test_user_likes)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading environment for data access...")

from environments.slate_env import SlateRecSimEnvironment

# Matches actual constructor in src/environments/slate_env.py
env = SlateRecSimEnvironment()

train_df        = env.train_df          # columns: userId, movieId, rating, timestamp
test_user_likes = env.test_user_likes   # {userId: set(movieId)}
n_users         = len(env.valid_user_ids)

print(f"  Train interactions: {len(train_df):,}")
print(f"  Valid users: {n_users:,}")
print(f"  Test users with positives: {len(test_user_likes):,}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Compute item popularities from training set
# ─────────────────────────────────────────────────────────────────────────────
print("\nComputing item popularities...")

# Only count positive interactions (rating >= 4.0) — same threshold as test
train_pos = train_df[train_df['rating'] >= 4.0]
item_counts = Counter(train_pos['movieId'].tolist())

# Normalize: pop(i) = (users who rated i positively) / total_users
item_pop = {item: count / n_users for item, count in item_counts.items()}

# ✅ BUG FIX: floor for novelty = rarest training item (not 1e-10)
# Use a default if item_pop is empty, although it shouldn't be.
if item_pop:
    min_pop = min(item_pop.values())
    max_pop = max(item_pop.values())
else:
    min_pop = 1e-6
    max_pop = 1.0

print(f"  Popularity range: [{min_pop:.6f}, {max_pop:.4f}]")
print(f"  Items with popularity data: {len(item_pop):,}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Metric functions
# ─────────────────────────────────────────────────────────────────────────────

def serendipity_at_k(slate_ids, positives_set, pop_dict):
    """
    Serendipity = mean(relevance × unexpectedness) over slate.
    Items unseen in training (pop=0) get 1e-6 ≈ 0 popularity → unexpectedness ≈ 1.
    This is intentional: a relevant item the model never saw is maximally serendipitous.
    """
    scores = []
    for item in slate_ids:
        rel  = 1.0 if item in positives_set else 0.0
        pop  = pop_dict.get(item, 1e-6)          # ✅ safe for serendipity
        scores.append(rel * (1.0 - pop))
    return float(np.mean(scores))

def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    """
    Novelty = Mean Self-Information = mean(-log2(pop)) over slate.
    ✅ BUG FIX: unseen items get min_pop_floor, not 1e-10.
    Prevents artificially inflating novelty for test-set-only items.
    """
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)   # ✅ fixed floor
        scores.append(-np.log2(pop + 1e-10))
    return float(np.mean(scores))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: Load slate CSV and parse
# ─────────────────────────────────────────────────────────────────────────────
print("\nLoading per-episode slate outputs...")
slates_df = pd.read_csv("artifacts/per_episode_slates_all.csv")

print(f"  Rows: {len(slates_df):,}")
print(f"  Models: {sorted(slates_df['model'].unique().tolist())}")

# Parse slate string "id1|id2|...|id10" → list of ints
def parse_slate(slate_str):
    if pd.isna(slate_str): return []
    return [int(x) for x in str(slate_str).split("|") if x.strip()]

slates_df['slate_ids'] = slates_df['slate'].apply(parse_slate)

# Validate slate length
slate_lens = slates_df['slate_ids'].apply(len)
print(f"  Slate lengths: min={slate_lens.min()}, max={slate_lens.max()}, "
      f"mean={slate_lens.mean():.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: Compute per-episode metrics for every model
# ─────────────────────────────────────────────────────────────────────────────
print("\nComputing per-episode serendipity and novelty...")

episode_results = []

for idx, row in slates_df.iterrows():
    user_id    = row['userId']
    model_name = row['model']
    slate_ids  = row['slate_ids']
    positives  = test_user_likes.get(user_id, set())

    episode_results.append({
        'model':          model_name,
        'userId':         user_id,
        'serendipity@10': serendipity_at_k(slate_ids, positives, item_pop),
        'novelty@10':     novelty_at_k(slate_ids, item_pop, min_pop),
    })

episode_df = pd.DataFrame(episode_results)
episode_df.to_csv("artifacts/per_episode_new_metrics.csv", index=False)
print(f"  Saved per-episode metrics → artifacts/per_episode_new_metrics.csv")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: Aggregate per model + Wilcoxon vs Kronos Full
# ─────────────────────────────────────────────────────────────────────────────
from scipy import stats as scipy_stats

print("\nAggregating by model...")

# Identify Kronos Full label — adjusting for exact label found in peek_slates.py
# Using "Kronos Full — ML-25M" as primary comparison
KRONOS_LABEL = "Kronos Full — ML-25M"

# Get Kronos Full episode-level arrays for significance testing
kronos_ser = episode_df[episode_df['model'] == KRONOS_LABEL]['serendipity@10'].values
kronos_nov = episode_df[episode_df['model'] == KRONOS_LABEL]['novelty@10'].values

if len(kronos_ser) == 0:
    print(f"\n⚠️  WARNING: '{KRONOS_LABEL}' not found in model labels.")
    print(f"   Available labels: {sorted(episode_df['model'].unique().tolist())}")
    print("   Update KRONOS_LABEL above and re-run.")

aggregated = []
for model_name, group in episode_df.groupby('model'):
    ser_vals = group['serendipity@10'].values
    nov_vals = group['novelty@10'].values

    row = {
        'model':           model_name,
        'serendipity@10':  round(float(np.mean(ser_vals)), 4),
        'serendipity_se':  round(float(scipy_stats.sem(ser_vals)), 4),
        'novelty@10':      round(float(np.mean(nov_vals)), 4),
        'novelty_se':      round(float(scipy_stats.sem(nov_vals)), 4),
        'n_episodes':      len(ser_vals),
    }

    # Wilcoxon signed-rank vs Kronos Full (Bonferroni-corrected)
    if model_name != KRONOS_LABEL and len(kronos_ser) == len(ser_vals):
        try:
            _, p_ser = scipy_stats.wilcoxon(kronos_ser, ser_vals)
            _, p_nov = scipy_stats.wilcoxon(kronos_nov, nov_vals)
            n_comparisons = len(episode_df['model'].unique()) - 1
            row['p_serendipity_vs_kronos'] = round(
                min(p_ser * n_comparisons, 1.0), 4)   # Bonferroni
            row['p_novelty_vs_kronos']     = round(
                min(p_nov * n_comparisons, 1.0), 4)
        except Exception as e:
            row['p_serendipity_vs_kronos'] = None
            row['p_novelty_vs_kronos']     = None

    aggregated.append(row)

agg_df = pd.DataFrame(aggregated).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models.csv", index=False)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: Print Table 2 extension
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("NEW METRICS — TABLE 2 EXTENSION")
print("="*70)
print(f"{'Model':<30} {'Seren@10':>10} {'±SE':>7} {'Nov@10':>10} {'±SE':>7} {'p(Seren)':>10}")
print("-"*70)
for _, r in agg_df.iterrows():
    p_str = f"{r.get('p_serendipity_vs_kronos', 'ref')}" \
            if r['model'] != KRONOS_LABEL else "  (ref)"
    if p_str is None: p_str = "N/A"
    print(f"{r['model']:<30} "
          f"{r['serendipity@10']:>10.4f} "
          f"{r['serendipity_se']:>7.4f} "
          f"{r['novelty@10']:>10.4f} "
          f"{r['novelty_se']:>7.4f} "
          f"{str(p_str)[:10]:>10}")

print("="*70)
print("\nDone. Results saved to artifacts/new_metrics_all_models.csv")
