#!/usr/bin/env python3
"""diagnose_recall40_yelp.py — Check if BPR+SBERT pool contains test positives."""

import os, sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment
from src.utils.candidate_generators_yelp import (
    _load_sbert_model_and_embeddings,
    _load_bpr_components,
    get_discovery_recommendations,
)

print("Loading environment...")
env = YelpSlateRecSimEnvironment()

user_to_pos = (
    env.test_df[env.test_df["rating"] >= 4.0]
    .groupby("userId")["itemId"].apply(set).to_dict()
)

print("Building BPR + SBERT caches...")
user_ids = env.train_df["userId"].unique()
HISTORY_CACHE = env.train_df.groupby("userId")["itemId"].apply(list).to_dict()

_bpr_model, _bpr_dataset = _load_bpr_components()
_u_map, _, _i_map, _ = _bpr_dataset.mapping()
_rev_i = {v: k for k, v in _i_map.items()}
_all_i = list(_i_map.values())

BPR_CACHE = {}
for uid in tqdm(user_ids, desc="BPR cache"):
    if uid in _u_map:
        scores = _bpr_model.predict(_u_map[uid], _all_i)
        BPR_CACHE[uid] = [_rev_i[i] for i in np.argsort(-scores)[:120]]
    else:
        BPR_CACHE[uid] = []

SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE[uid][-5:], n=20)
               for uid in tqdm(user_ids, desc="SBERT cache")}

NUM_CANDIDATES = 40

def build_pool_ids(uid):
    bpr_all = BPR_CACHE.get(uid, [])
    sbert_c = SBERT_CACHE.get(uid, [])
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    return set(pool)

print("\n" + "=" * 70)
print("  RECALL@40 DIAGNOSTIC — YELP")
print("=" * 70)

hits_at_40 = 0; total_positives = 0; users_with_any_hit = 0; total_users = 0
hit_counts = []

for uid in tqdm(env.valid_user_ids, desc="Checking pools"):
    positives = user_to_pos.get(uid, set())
    if not positives: continue
    total_users += 1
    pool = build_pool_ids(uid)
    overlap = pool & positives
    total_positives += len(positives)
    hits_at_40 += len(overlap)
    hit_counts.append(len(overlap))
    if overlap: users_with_any_hit += 1

recall_40 = hits_at_40 / total_positives if total_positives > 0 else 0
user_hit_rate = users_with_any_hit / total_users if total_users > 0 else 0

print(f"\n  Total valid users evaluated:   {total_users:,}")
print(f"  Total test positives:          {total_positives:,}")
print(f"  Positives found in pools:      {hits_at_40:,}")
print(f"  Recall@40:                     {recall_40:.4f}  ({recall_40*100:.2f}%)")
print(f"  Users with ≥1 hit in pool:     {users_with_any_hit:,}  ({user_hit_rate*100:.1f}%)")
print(f"  Avg positives per user:        {total_positives/total_users:.1f}")
print(f"  Avg hits in pool per user:     {np.mean(hit_counts):.3f}")
print()

if user_hit_rate < 0.10:
    print("  🔴 Pool is bottleneck. BPR needs improvement.")
elif user_hit_rate < 0.25:
    print("  🟡 Pool is marginal. Proceed with caution.")
else:
    print("  🟢 Pool has sufficient coverage. Good to train.")
print("=" * 70)
