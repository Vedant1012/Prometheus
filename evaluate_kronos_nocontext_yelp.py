#!/usr/bin/env python3
"""
evaluate_kronos_nocontext_yelp.py — Evaluate Kronos No-Context on Yelp (full population).

Loads the final No-Context generator checkpoint and evaluates with
context vectors zeroed out (matching training conditions).
Output: artifacts/eval_kronos_nocontext_yelp.csv
"""

import os, sys
import numpy as np
import pandas as pd
import torch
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
SLATE_SIZE = 10
EMBEDDING_DIM = 384
STATE_SIZE = 389
HIDDEN_DIM = 256
NUM_CANDIDATES = 40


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
    embs  = np.array(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs  = embs / norms
    sim_matrix = embs @ embs.T
    n = len(embs)
    total_sim = (sim_matrix.sum() - n) / (n * (n - 1))
    return float(1.0 - total_sim)

def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives: return 0.0
    slate    = slate[:k]
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    dcg, seen_embs = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            item_emb  = get_emb(item)
            item_norm = np.linalg.norm(item_emb) + 1e-9
            if not seen_embs:
                novelty = 1.0
            else:
                sims    = [float(np.dot(item_emb, e) / (item_norm * (np.linalg.norm(e) + 1e-9))) for e in seen_embs]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)
            dcg += novelty / np.log2(rank + 2)
            seen_embs.append(item_emb)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


# ── Pool Builder (matches evaluate_yelp_fullpop.py exactly) ──────────────────
def build_pool(uid, item_embeddings, bpr_cache, sbert_cache):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all  = bpr_cache.get(uid, [])
    sbert_c  = sbert_cache.get(uid, [])
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    if not pool: pool = list(item_embeddings.keys())[:NUM_CANDIDATES]
    def _get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  EVALUATING KRONOS NO-CONTEXT ON YELP (FULL POPULATION)")
    print("=" * 70)

    env = YelpSlateRecSimEnvironment()
    print(f"  Valid users: {len(env.valid_user_ids):,}")

    # Load embeddings — same source as evaluate_yelp_fullpop.py
    _, sbert_raw, _, _ = _load_sbert_model_and_embeddings()
    item_embeddings = {
        mid: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for mid, v in sbert_raw.items()
    }

    user_to_pos = (
        env.test_df[env.test_df["rating"] >= 4.0]
        .groupby("userId")["itemId"].apply(set).to_dict()
    )

    print("\nPre-caching BPR + SBERT + History + AvgRating...")
    user_ids         = env.train_df["userId"].unique()
    HISTORY_CACHE    = env.train_df.groupby("userId")["itemId"].apply(list).to_dict()
    AVG_RATING_CACHE = env.train_df.groupby("userId")["rating"].mean().to_dict()

    _bpr_model, _bpr_dataset = _load_bpr_components()
    _u_map, _, _i_map, _ = _bpr_dataset.mapping()
    _rev_i = {v: k for k, v in _i_map.items()}
    _all_i = list(_i_map.values())

    BPR_CACHE = {}
    for _uid in tqdm(user_ids, desc="BPR cache"):
        if _uid in _u_map:
            _scores = _bpr_model.predict(_u_map[_uid], _all_i)
            BPR_CACHE[_uid] = [_rev_i[i] for i in np.argsort(-_scores)[:120]]
        else:
            BPR_CACHE[_uid] = []

    SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE[uid][-5:], n=20)
                   for uid in tqdm(user_ids, desc="SBERT cache")}
    print("Caches ready.")

    # Load generator
    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)

    ckpt_path = 'artifacts/models_kronos_nocontext_yelp/generator_kronos_nocontext_yelp_episode_20000.pth'
    if not os.path.exists(ckpt_path):
        print(f"Error: {ckpt_path} not found. Run train_kronos_nocontext_yelp.py first.")
        sys.exit(1)

    generator.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    generator.eval()
    print(f"  ✅ Generator loaded from {ckpt_path}")

    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()

    for uid in tqdm(list(env.valid_user_ids), desc="Evaluating Kronos No-Context Yelp"):
        user_hist = HISTORY_CACHE.get(uid, [])
        if not user_hist: continue

        pool_ids, cand_embs = build_pool(
            uid, item_embeddings, BPR_CACHE, SBERT_CACHE
        )
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)

        so = UserState(uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(AVG_RATING_CACHE.get(uid, 3.5))
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        sv = state_to_vector(so, env)
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices, _ = generator.choose_actions(state_t, cand_t, deterministic=True)
            slate = [pool_ids[i] for i in action_indices[0].cpu().numpy()]

        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
        all_recs.update(slate)

    coverage = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0

    print("\n" + "=" * 90)
    print(f"  {'Model':<35} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 90)
    print(f"  {'Kronos No-Context — Yelp':<35} {np.mean(ndcgs):>9.4f}  {np.mean(ilds):>9.4f}  "
          f"{np.mean(alpha_ndcgs):>9.4f}  {np.mean(hits):>9.4f}  {coverage:>9.4f}")
    print("=" * 90)

    os.makedirs("artifacts", exist_ok=True)
    result_df = pd.DataFrame([{
        "model": "Kronos No-Context — Yelp",
        "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
        "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
        "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
        "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
        "coverage": coverage,
    }])
    result_df.to_csv("artifacts/eval_kronos_nocontext_yelp.csv", index=False)
    print(f"  ✅ Results → artifacts/eval_kronos_nocontext_yelp.csv")

if __name__ == "__main__":
    main()
