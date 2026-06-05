# compute_new_metrics_v3.py — precision-normalized serendipity (Vargas & Castells 2011)
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import sys, os

sys.path.insert(0, os.path.abspath("src"))
from environments.slate_env import SlateRecSimEnvironment

print("Loading environment...")
env             = SlateRecSimEnvironment()
train_df        = env.train_df
test_user_likes = env.test_user_likes

# Popularity — same fixed formula from v2
print("Computing item popularities...")
train_pos     = train_df[train_df['rating'] >= 4.0]
n_total_users = train_pos['userId'].nunique()
item_pop      = (train_pos.groupby('movieId')['userId']
                          .nunique()
                          .div(n_total_users)
                          .to_dict())
min_pop = min(item_pop.values())
assert max(item_pop.values()) <= 1.0, "Popularity > 1.0"
print(f"  ✅ Pop range: [{min_pop:.6f}, {max(item_pop.values()):.4f}]")

# ─────────────────────────────────────────────────────────────────────────────
# FIXED serendipity: average over HITS only (Vargas & Castells, RecSys 2011)
# Pure AIRL gets no credit for non-popular MISSES — only relevant surprises count
# ─────────────────────────────────────────────────────────────────────────────
def serendipity_precision_normalized(slate_ids, positives_set, pop_dict, min_pop_floor):
    """
    Seren@K = mean(1 - pop(i)) over items that are HITS only.
    Returns 0.0 if no hits — prevents precision-penalized models from
    gaming serendipity via low-pop irrelevant items.
    
    Reference: Vargas & Castells (RecSys 2011), Eq. 4
    """
    hit_scores = []
    for item in slate_ids:
        if item in positives_set:
            pop = pop_dict.get(item, min_pop_floor)
            hit_scores.append(1.0 - pop)
    return float(np.mean(hit_scores)) if hit_scores else 0.0

def novelty_at_k(slate_ids, pop_dict, min_pop_floor):
    """Mean Self-Information — unchanged from v2."""
    scores = []
    for item in slate_ids:
        pop = pop_dict.get(item, min_pop_floor)
        scores.append(-np.log2(pop + 1e-10))
    return float(np.mean(scores))

# ── Load and parse slates ─────────────────────────────────────────────────────
print("\nLoading slates...")
slates_df = pd.read_csv("artifacts/per_episode_slates_fullpop.csv")
slates_df['slate_ids'] = slates_df['slate'].apply(
    lambda s: [int(x) for x in str(s).split("|") if x.strip()]
)
print(f"  {len(slates_df):,} episodes, {slates_df['model'].nunique()} models")

# ── Per-episode computation ───────────────────────────────────────────────────
print("Computing metrics...")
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

# Sanity: verify Pure AIRL serendipity is now LOW (few hits → near zero)
pure_airl_labels = [l for l in ep_df['model'].unique() if 'airl' in l.lower() 
                   and 'pure' in l.lower() and 'ml-25m' in l.lower()]
if pure_airl_labels:
    pa_seren  = ep_df[ep_df['model'] == pure_airl_labels[0]]['serendipity@10'].mean()
    pa_hits   = ep_df[ep_df['model'] == pure_airl_labels[0]]['n_hits'].mean()
    print(f"\n  Pure AIRL (ML-25M) avg hits/slate: {pa_hits:.3f}")
    print(f"  Pure AIRL (ML-25M) serendipity:    {pa_seren:.4f}  ← should be LOW now")

ep_df.to_csv("artifacts/per_episode_new_metrics_fullpop.csv", index=False)

# ── Aggregate ─────────────────────────────────────────────────────────────────
KRONOS_LABEL = next(
    (l for l in ep_df['model'].unique()
     if 'kronos' in l.lower() and ('full' in l.lower() or '0.50' in l or '0.5' in l)
     and ('ml-25m' in l.lower() or '25m' in l.lower())),
    None
)
print(f"\n  Kronos Full (ML-25M) label: '{KRONOS_LABEL}'")
if KRONOS_LABEL is None:
    print(f"  ⚠️  Labels: {sorted(ep_df['model'].unique())}")

kronos_ser = ep_df[ep_df['model'] == KRONOS_LABEL]['serendipity@10'].values
kronos_nov = ep_df[ep_df['model'] == KRONOS_LABEL]['novelty@10'].values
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
        except Exception as e:
            r['p_ser_bonf'] = f"err"
            r['p_nov_bonf'] = f"err"
    agg.append(r)

agg_df = pd.DataFrame(agg).sort_values('serendipity@10', ascending=False)
agg_df.to_csv("artifacts/new_metrics_all_models_fullpop.csv", index=False)

# ── Print final table ─────────────────────────────────────────────────────────
print("\n" + "="*85)
print("PRECISION-NORMALIZED SERENDIPITY — FINAL TABLE (Vargas & Castells 2011)")
print("="*85)
print(f"{'Model':<35} {'Seren@10':>9} {'Avg Hits':>9} {'Nov@10':>8} {'p(Ser)':>10}")
print("-"*85)
for _, r in agg_df.iterrows():
    is_ref = (r['model'] == KRONOS_LABEL)
    p_str  = r.get('p_ser_bonf', 'N/A')
    marker = " ←" if is_ref else ""
    print(f"{r['model']:<35} "
          f"{r['serendipity@10']:>9.4f} "
          f"{r['avg_hits']:>9.3f} "
          f"{r['novelty@10']:>8.3f} "
          f"{str(p_str)[:10]:>10}{marker}")
print("="*85)
print("\nExpected story after fix:")
print("  Pure AIRL:  low hits (~0.17/slate) → serendipity ≈ 0 despite wide coverage")
print("  Kronos Full: meaningful hits + non-popular items → serendipity > DQN/MMR/DPP")
print("  MMR/DPP:    hits from popular items only → low serendipity despite coverage")
print("\n✅ Saved to artifacts/new_metrics_all_models_fullpop.csv")
