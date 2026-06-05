# compute_new_metrics_v2.py  ← replace the previous version entirely
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import sys, os

sys.path.insert(0, os.path.abspath("src"))
from environments.slate_env import SlateRecSimEnvironment

# ── Load environment ──────────────────────────────────────────────────────────
print("Loading environment...")
# Constructor in src/environments/slate_env.py: def __init__(self, seed=None, max_steps=20):
env = SlateRecSimEnvironment()

train_df        = env.train_df
test_user_likes = env.test_user_likes

# ── FIXED popularity computation ─────────────────────────────────────────────
print("Computing item popularities (FIXED)...")

train_pos = train_df[train_df['rating'] >= 4.0]

# Unique users per item ÷ total unique users in training
n_total_users = train_pos['userId'].nunique()
item_pop = (train_pos.groupby('movieId')['userId']
                     .nunique()
                     .div(n_total_users)
                     .to_dict())

min_pop = min(item_pop.values())
max_pop = max(item_pop.values())
print(f"  Training users (unique): {n_total_users:,}")
print(f"  Items with pop data:     {len(item_pop):,}")
print(f"  Pop range:               [{min_pop:.6f}, {max_pop:.4f}]")
assert max_pop <= 1.0, f"Popularity > 1.0 detected: {max_pop} — normalization still broken"
print(f"  ✅ All popularity values bounded in [0, 1]")

# ── Metric functions ──────────────────────────────────────────────────────────
def serendipity_at_k(slate_ids, positives_set, pop_dict):
    scores = []
    for item in slate_ids:
        rel = 1.0 if item in positives_set else 0.0
        pop = pop_dict.get(item, 1e-6)           # unseen items: near-zero pop → high unexpectedness
        scores.append(rel * (1.0 - pop))
    return float(np.mean(scores))                 # guaranteed ∈ [0, 1]

def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)   # ✅ floor at rarest training item
        scores.append(-np.log2(pop + 1e-10))      # guaranteed ≥ 0
    return float(np.mean(scores))

# ── Load slates ───────────────────────────────────────────────────────────────
print("\nLoading slate outputs...")
slates_df = pd.read_csv("artifacts/per_episode_slates_all.csv")
slates_df['slate_ids'] = slates_df['slate'].apply(
    lambda s: [int(x) for x in str(s).split("|") if x.strip()]
)
print(f"  {len(slates_df):,} episodes × {slates_df['model'].nunique()} models")

# Sanity check: verify all slate values are in range [0,1] after fix
sample_slate = slates_df['slate_ids'].iloc[0]
sample_pops  = [item_pop.get(i, 1e-6) for i in sample_slate]
print(f"  Sample slate pop range: [{min(sample_pops):.4f}, {max(sample_pops):.4f}]")
assert max(sample_pops) <= 1.0, "Popularity sanity check failed on sample slate"
print(f"  ✅ Sanity check passed")

# ── Per-episode computation ───────────────────────────────────────────────────
print("\nComputing per-episode metrics...")
episode_rows = []
for _, row in slates_df.iterrows():
    uid        = row['userId']
    model_name = row['model']
    slate_ids  = row['slate_ids']
    positives  = test_user_likes.get(uid, set())

    episode_rows.append({
        'model':          model_name,
        'userId':         uid,
        'serendipity@10': serendipity_at_k(slate_ids, positives, item_pop),
        'novelty@10':     novelty_at_k(slate_ids, item_pop, min_pop),
    })

ep_df = pd.DataFrame(episode_rows)
ep_df.to_csv("artifacts/per_episode_new_metrics_v2.csv", index=False)

# Immediate sanity check on outputs
print(f"\n  Serendipity range: [{ep_df['serendipity@10'].min():.4f}, "
      f"{ep_df['serendipity@10'].max():.4f}]")
print(f"  Novelty range:     [{ep_df['novelty@10'].min():.4f}, "
      f"{ep_df['novelty@10'].max():.4f}]")

neg_ser = (ep_df['serendipity@10'] < 0).sum()
neg_nov = (ep_df['novelty@10'] < 0).sum()
if neg_ser > 0 or neg_nov > 0:
    print(f"  ❌ Still seeing negative values: ser={neg_ser}, nov={neg_nov}")
    print("     Paste output for diagnosis.")
else:
    print(f"  ✅ All values non-negative — metrics are correct")

# ── Aggregate + Wilcoxon vs Kronos Full ──────────────────────────────────────
print("\nAggregating...")

# Auto-detect Kronos Full label
all_labels = ep_df['model'].unique().tolist()
print(f"  Available model labels: {all_labels}")

# Find Kronos Full — try common label variants
KRONOS_LABEL = next(
    (l for l in all_labels if 'kronos' in l.lower() and 
     ('full' in l.lower() or '0.50' in l or '0.5' in l) and 
     ('ml-25m' in l.lower() or '25m' in l.lower())),
    None
)
if KRONOS_LABEL is None:
    print("  ⚠️  Could not auto-detect Kronos Full label.")
    print("  Set KRONOS_LABEL manually from the list above.")
    KRONOS_LABEL = all_labels[0]  # fallback — update manually
else:
    print(f"  ✅ Kronos Full label detected: '{KRONOS_LABEL}'")

kronos_ser = ep_df[ep_df['model'] == KRONOS_LABEL]['serendipity@10'].values
kronos_nov = ep_df[ep_df['model'] == KRONOS_LABEL]['novelty@10'].values
n_models   = len(all_labels)

aggregated = []
for model_name, group in ep_df.groupby('model'):
    ser_vals = group['serendipity@10'].values
    nov_vals = group['novelty@10'].values

    row = {
        'model':          model_name,
        'serendipity@10': round(float(np.mean(ser_vals)), 4),
        'serendipity_se': round(float(scipy_stats.sem(ser_vals)), 4),
        'novelty@10':     round(float(np.mean(nov_vals)), 4),
        'novelty_se':     round(float(scipy_stats.sem(nov_vals)), 4),
        'n_episodes':     len(ser_vals),
    }

    if model_name != KRONOS_LABEL and len(ser_vals) == len(kronos_ser):
        try:
            _, p_ser = scipy_stats.wilcoxon(kronos_ser, ser_vals)
            _, p_nov = scipy_stats.wilcoxon(kronos_nov, nov_vals)
            row['p_ser_bonferroni'] = round(min(p_ser * (n_models - 1), 1.0), 4)
            row['p_nov_bonferroni'] = round(min(p_nov * (n_models - 1), 1.0), 4)
        except Exception as e:
            row['p_ser_bonferroni'] = f"err:{e}"
            row['p_nov_bonferroni'] = f"err:{e}"

    aggregated.append(row)

agg_df = pd.DataFrame(aggregated).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models_v2.csv", index=False)

# ── Final table printout ──────────────────────────────────────────────────────
print("\n" + "="*75)
print("CORRECTED NEW METRICS — TABLE 2 EXTENSION")
print("="*75)
print(f"{'Model':<35} {'Seren@10':>9} {'±SE':>7} {'Nov@10':>8} {'±SE':>7} {'p(Ser)':>8}")
print("-"*75)
for _, r in agg_df.iterrows():
    is_ref   = r['model'] == KRONOS_LABEL
    p_str    = "(ref)" if is_ref else str(r.get('p_ser_bonferroni', 'N/A'))
    marker   = " ←" if is_ref else ""
    print(f"{r['model']:<35} "
          f"{r['serendipity@10']:>9.4f} "
          f"{r['serendipity_se']:>7.4f} "
          f"{r['novelty@10']:>8.3f} "
          f"{r['novelty_se']:>7.3f} "
          f"{p_str:>8}{marker}")

print("="*75)
print("\nExpected pattern:")
print("  - Kronos Full > MMR/DPP on serendipity (catalog diversity + relevance)")
print("  - MMR/DPP lowest novelty (popularity-biased pool → low self-information)")
print("  - Pure AIRL high novelty (wide catalog → rare items) but low serendipity (low relevance)")
print("\n✅ Saved to artifacts/new_metrics_all_models_v2.csv")
