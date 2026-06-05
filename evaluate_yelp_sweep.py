#!/usr/bin/env python3
"""
evaluate_yelp_sweep.py — Evaluate all λ sweep checkpoints on Yelp.

Evaluates λ ∈ {0.0, 0.10, 0.25, 0.50, 0.75} using 1,000 sampled users.
Output: artifacts/eval_yelp_lambda_sweep.csv
"""

import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators_yelp import (
    _load_sbert_model_and_embeddings,
    _load_bpr_components,
    get_discovery_recommendations,
)
from train_composition_agent_yelp import state_to_vector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM = 389, 384, 256
NUM_CANDIDATES, SLATE_SIZE = 40, 10
NUM_EPISODES = 1000

# ── Metrics ──────────────────────────────────────────────────────────────────
def ndcg_at_k(slate_ids, positives, k=10):
    dcg, idcg = 0.0, 0.0
    for i, mid in enumerate(slate_ids[:k]):
        if mid in positives:
            dcg += 1.0 / np.log2(i + 2)
    for i in range(min(len(positives), k)):
        idcg += 1.0 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def ild(slate_ids, item_embeddings):
    embs = [item_embeddings[mid] for mid in slate_ids if mid in item_embeddings]
    if len(embs) < 2: return 0.0
    embs = np.array(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs = embs / norms
    sim = embs @ embs.T
    n = len(embs)
    return float(1.0 - (sim.sum() - n) / (n * (n - 1)))

def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives: return 0.0
    slate = slate[:k]
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    dcg, seen = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            ie = get_emb(item)
            inorm = np.linalg.norm(ie) + 1e-9
            if not seen:
                novelty = 1.0
            else:
                sims = [float(np.dot(ie, e) / (inorm * (np.linalg.norm(e) + 1e-9))) for e in seen]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)
            dcg += novelty / np.log2(rank + 2)
            seen.append(ie)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0

# ── Candidate Pool ───────────────────────────────────────────────────────────
def build_pool(uid, item_embeddings, bpr_cache, sbert_cache):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all = bpr_cache.get(uid, [])
    sbert_c = sbert_cache.get(uid, [])
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    if not pool: pool = list(item_embeddings.keys())[:NUM_CANDIDATES]
    def _get(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    embs = torch.FloatTensor(np.stack([_get(mid) for mid in pool]))
    return pool, embs

# ── Evaluate one model ───────────────────────────────────────────────────────
def evaluate_model(label, ckpt, env, item_embeddings,
                   bpr_cache, sbert_cache, history_cache, avg_rating_cache,
                   user_to_pos, sampled_users):
    model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
    model.eval()
    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()

    for uid in tqdm(sampled_users, desc=f"  {label}", leave=False):
        hist = history_cache.get(uid, [])
        if not hist: continue
        pool_ids, cand_embs = build_pool(uid, item_embeddings, bpr_cache, sbert_cache)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)
        so = UserState(uid)
        so.rating_count = len(hist)
        so.avg_rating = float(avg_rating_cache.get(uid, 3.5))
        so.session_length = 0
        so.time_since_last = 0.0
        so.genre_diversity = 0.0
        so.recent_history_ids = hist[-5:]
        sv = state_to_vector(so, env)
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            ai, _ = model.choose_actions(state_t, cand_t, deterministic=True)
            slate = [pool_ids[i] for i in ai[0].tolist()]
        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
        all_recs.update(slate)

    cov = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0
    return {
        "model": label, "lambda": label,
        "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
        "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
        "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
        "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
        "coverage": cov,
    }

# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("  KRONOS λ SWEEP — YELP")
    print("=" * 70)

    env = YelpSlateRecSimEnvironment()
    _, sbert_raw, _, _ = _load_sbert_model_and_embeddings()
    item_embeddings = {
        mid: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for mid, v in sbert_raw.items()
    }
    user_to_pos = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["itemId"].apply(set).to_dict()

    user_ids = env.train_df["userId"].unique()
    HISTORY_CACHE = env.train_df.groupby("userId")["itemId"].apply(list).to_dict()
    AVG_RATING_CACHE = env.train_df.groupby("userId")["rating"].mean().to_dict()

    _bpr_model, _bpr_dataset = _load_bpr_components()
    _u_map, _, _i_map, _ = _bpr_dataset.mapping()
    _rev_i = {v: k for k, v in _i_map.items()}
    _all_i = list(_i_map.values())
    BPR_CACHE = {}
    for uid in tqdm(user_ids, desc="BPR cache"):
        if uid in _u_map:
            BPR_CACHE[uid] = [_rev_i[i] for i in np.argsort(-_bpr_model.predict(_u_map[uid], _all_i))[:120]]
        else:
            BPR_CACHE[uid] = []
    SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE[uid][-5:], n=20)
                   for uid in tqdm(user_ids, desc="SBERT cache")}

    rng = np.random.RandomState(42)
    sampled_users = rng.choice(env.valid_user_ids, size=NUM_EPISODES, replace=False).tolist()
    print(f"  Pre-sampled {len(sampled_users)} users (same for all models)")

    SWEEP = [
        ("λ=0.0 (Pure AIRL)", "artifacts/models_airl_pure_yelp/airl_pure_episode_20000.pth"),
        ("λ=0.10",            "artifacts/models_kronos_yelp_lambda010/generator_kronos_yelp_episode_20000.pth"),
        ("λ=0.25",            "artifacts/models_kronos_yelp_lambda025/generator_kronos_yelp_episode_20000.pth"),
        ("λ=0.50 (Kronos)",   "artifacts/models_kronos_yelp/generator_kronos_yelp_episode_20000.pth"),
        ("λ=0.75",            "artifacts/models_kronos_yelp_lambda075/generator_kronos_yelp_episode_20000.pth"),
    ]

    results = []
    for label, ckpt in SWEEP:
        if not os.path.exists(ckpt):
            print(f"  ⚠️  Skipping {label} — {ckpt} not found")
            continue
        r = evaluate_model(label, ckpt, env, item_embeddings,
                           BPR_CACHE, SBERT_CACHE, HISTORY_CACHE, AVG_RATING_CACHE,
                           user_to_pos, sampled_users)
        results.append(r)

    print("\n" + "=" * 90)
    print(f"  {'λ':<25} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 90)
    for r in results:
        print(f"  {r['model']:<25} {r['ndcg@10']:>9.4f}  {r['ild']:>9.4f}  "
              f"{r['alpha_ndcg']:>9.4f}  {r['hit_rate']:>9.4f}  {r['coverage']:>9.4f}")
    print("=" * 90)

    pd.DataFrame(results).to_csv("artifacts/eval_yelp_lambda_sweep.csv", index=False)
    print("✅ Saved to artifacts/eval_yelp_lambda_sweep.csv")
