#!/usr/bin/env python3
"""
test_pool_size.py — Quick test: does MMR's advantage shrink with a larger candidate pool?
Evaluates MMR at pool sizes 40, 80, and 120 to see if NDCG/ILD change.
No model retraining needed — MMR is a heuristic.
Also computes Recall@K for each pool size to see if hits improve.
"""
import os, sys, joblib
import numpy as np
import torch
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())
from src.environments.slate_env import SlateRecSimEnvironment
from src.utils.candidate_generators import (
    get_precision_recommendations as bpr_fn,
    get_discovery_recommendations as sbert_fn,
)

EMBEDDING_DIM = 384
SLATE_SIZE = 10

def build_pool_variable(uid, user_hist, movie_emb, pool_size=40):
    """Build candidate pool of variable size."""
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=40) or []
    
    seen, pool = set(), []
    for mid in bpr_all[:pool_size//2] + sbert_c + bpr_all[pool_size//2:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == pool_size:
            break
    
    # If still short, pad with random items from catalog
    if len(pool) < pool_size:
        catalog_ids = list(movie_emb.keys())
        rng_pad = np.random.default_rng(42)
        rng_pad.shuffle(catalog_ids)
        for mid in catalog_ids:
            if mid not in seen:
                pool.append(mid)
                seen.add(mid)
            if len(pool) == pool_size:
                break
    
    def _get_emb(mid):
        v = movie_emb.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    
    return pool, np.stack([_get_emb(mid) for mid in pool])


def ndcg_at_k(slate, positives, k=10):
    dcg = sum(1.0 / np.log2(i + 2) for i, mid in enumerate(slate[:k]) if mid in positives)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


def ild(slate, movie_emb):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = []
    for mid in slate:
        v = movie_emb.get(mid, zero_vec)
        embs.append(v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
    embs = np.array(embs)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs_norm = embs / norms
    n = len(embs_norm)
    if n < 2:
        return 0.0
    sim = embs_norm @ embs_norm.T
    total = sum(1 - sim[i][j] for i in range(n) for j in range(i+1, n))
    return total / (n * (n-1) / 2)


def eval_mmr(pool_ids, embs_norm, rel_scores, lam=0.5):
    selected, remaining = [], list(range(len(pool_ids)))
    for _ in range(SLATE_SIZE):
        if not remaining:
            break
        if not selected:
            best = max(remaining, key=lambda i: rel_scores[i])
        else:
            sel_embs = embs_norm[selected]
            scores = [(1 - lam) * rel_scores[i] - lam * float(np.max(embs_norm[i] @ sel_embs.T))
                      for i in remaining]
            best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return [pool_ids[i] for i in selected]


if __name__ == "__main__":
    print("Loading environment...")
    env = SlateRecSimEnvironment()
    movie_emb = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                 for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}
    
    user_to_pos = {}
    for _, row in env.test_df.iterrows():
        user_to_pos.setdefault(row['userId'], set()).add(row['movieId'])
    
    rng = np.random.default_rng(seed=42)
    N_EPISODES = 500
    
    # Pre-sample users (same across all pool sizes)
    sampled_users = [int(rng.choice(env.valid_user_ids)) for _ in range(N_EPISODES)]
    
    for pool_size in [40, 80, 120]:
        ndcgs, ilds, hits, all_recs = [], [], [], set()
        recall_hits = 0
        
        for uid in tqdm(sampled_users, desc=f"MMR pool={pool_size}"):
            user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
            user_hist = user_data["movieId"].tolist()
            if not user_hist:
                continue
            
            pool_ids, embs = build_pool_variable(uid, user_hist, movie_emb, pool_size)
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
            embs_norm = embs / norms
            rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)
            
            positives = user_to_pos.get(uid, set())
            
            # Recall@K check
            if any(p in pool_ids for p in positives):
                recall_hits += 1
            
            slate = eval_mmr(pool_ids, embs_norm, rel_scores)
            ndcgs.append(ndcg_at_k(slate, positives))
            ilds.append(ild(slate, movie_emb))
            hits.append(1.0 if any(m in positives for m in slate) else 0.0)
            all_recs.update(slate)
        
        coverage = len(all_recs) / len(movie_emb)
        recall_k = recall_hits / len(sampled_users)
        
        print(f"\n  MMR (pool_size={pool_size}):")
        print(f"    Recall@{pool_size}: {recall_k:.4f} ({recall_k*100:.1f}%)")
        print(f"    NDCG@10:   {np.mean(ndcgs):.4f} ± {stats.sem(ndcgs):.4f}")
        print(f"    ILD:       {np.mean(ilds):.4f}")
        print(f"    Hit Rate:  {np.mean(hits):.4f}")
        print(f"    Coverage:  {coverage:.4f} ({len(all_recs)} items)")
        print()
