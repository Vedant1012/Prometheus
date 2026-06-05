import os
import sys
import argparse
import joblib
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from src.environments.slate_env import SlateRecSimEnvironment
from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
from src.utils.candidate_generators import (
    get_precision_recommendations as bpr_25m,
    get_discovery_recommendations as sbert_25m
)
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations as bpr_1m,
    get_discovery_recommendations as sbert_1m
)

# Configuration for Candidates
NUM_CANDIDATES = 40
EMBEDDING_DIM = 384

def build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn):
    """ Builds 40-item candidate pool exactly as in the paper and evaluation. """
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all  = bpr_fn(uid, n=120) or []
    sbert_c  = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break
    while len(pool) < NUM_CANDIDATES and pool:
        pool.append(pool[0])
    if not pool:
        pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    def _get_emb(mid):
        v = movie_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs

def evaluate_recall(env, movie_embeddings, bpr_fn, sbert_fn, episodes=1000):
    user_to_pos = {}
    for _, row in env.test_df.iterrows():
        user_to_pos.setdefault(row['userId'], set()).add(row['movieId'])
        
    rng = np.random.default_rng(seed=42)
    hits = 0
    total = 0
    
    for _ in tqdm(range(episodes), desc=f"Evaluating {env.__class__.__name__}"):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        
        if not user_hist:
            continue
            
        pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)
        positives = user_to_pos.get(uid, set())
        
        # Recall@40 Check: Does the 40-item pool contain ANY test positive for this user?
        if any(p in pool_ids for p in positives):
            hits += 1
        total += 1
            
    return hits / total if total > 0 else 0.0

if __name__ == "__main__":
    print("\n[1/2] Loading ML-1M Environment & Embeddings...")
    env_1m = SlateRecSimEnvironmentML1M()
    embs_1m = joblib.load('artifacts/ml1m_movie_embeddings.pkl')
    recall_1m = evaluate_recall(env_1m, embs_1m, bpr_1m, sbert_1m, episodes=1000)
    print(f"✅ ML-1M Recall@40: {recall_1m:.4f} ({recall_1m*100:.1f}%)")

    print("\n[2/2] Loading ML-25M Environment & Embeddings...")
    env_25m = SlateRecSimEnvironment()
    embs_25m = joblib.load('artifacts/movie_embeddings.pkl')
    recall_25m = evaluate_recall(env_25m, embs_25m, bpr_25m, sbert_25m, episodes=1000)
    print(f"✅ ML-25M Recall@40: {recall_25m:.4f} ({recall_25m*100:.1f}%)")
