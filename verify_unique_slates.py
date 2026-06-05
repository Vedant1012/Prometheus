#!/usr/bin/env python3
"""Quick check: unique slates for λ=0.50 across 1000 users (full eval count)."""
import os, sys, joblib
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = SlateRecSimEnvironment()
movie_emb = joblib.load("artifacts/movie_embeddings.pkl")

from src.utils.candidate_generators import (
    get_precision_recommendations as bpr_fn,
    get_discovery_recommendations as sbert_fn,
)

model = SlateGenerator(389, 384, 256, 40).to(DEVICE)
model.load_state_dict(torch.load(
    "artifacts/models_act3_kronos_ml25m_lambda050/generator_kronos_episode_20000.pth",
    map_location=DEVICE, weights_only=True))
model.eval()

EMBEDDING_DIM = 384
zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

def build_pool(uid, user_hist):
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == 40:
            break
    while len(pool) < 40 and pool:
        pool.append(pool[0])
    def _g(mid):
        v = movie_emb.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    return pool, torch.FloatTensor(np.stack([_g(m) for m in pool]))

rng = np.random.default_rng(seed=42)
N = 1000
all_slates = []
all_pools = []

for _ in tqdm(range(N), desc="Eval"):
    uid = int(rng.choice(env.valid_user_ids))
    ud = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
    uh = ud["movieId"].tolist()
    if not uh:
        continue
    pool_ids, cand_embs = build_pool(uid, uh)
    all_pools.append(tuple(pool_ids))
    
    so = UserState(uid)
    so.rating_count = len(uh)
    so.avg_rating = float(ud["rating"].mean())
    so.session_length = 0
    so.time_since_last = 0.0
    so.genre_diversity = 0.0
    so.recent_history_ids = uh[-5:]
    sv = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        actions, _ = model.choose_actions(sv, cand_embs.unsqueeze(0).to(DEVICE), deterministic=True)
        slate = tuple(pool_ids[i] for i in actions[0].tolist())
    all_slates.append(slate)

unique_slates = len(set(all_slates))
unique_pools = len(set(all_pools))
unique_items = len(set(item for s in all_slates for item in s))

print(f"\nλ=0.50 @ 1000 users:")
print(f"  Unique pools:  {unique_pools} / {len(all_pools)}")
print(f"  Unique slates: {unique_slates} / {len(all_slates)}")
print(f"  Unique items:  {unique_items}")
print(f"  Coverage:      {unique_items / len(movie_emb):.4f}")
