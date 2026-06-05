#!/usr/bin/env python3
"""
evaluate_yelp_fullpop.py â€” Full-population evaluation for yelp CDs & Vinyl.

Difference from evaluate_yelp.py:
  - Iterates over ALL valid users (not a random sample of 1,000)
  - Produces the definitive per-episode slate CSV for significance tests
  - Output: artifacts/eval_yelp_fullpop.csv
            artifacts/per_episode_slates_yelp_fullpop.csv
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment, UserState
from src.imitation_learning.generator  import SlateGenerator
from src.utils.candidate_generators_yelp import (
    _load_sbert_model_and_embeddings,
    _load_bpr_components,
    get_discovery_recommendations,
)
from train_composition_agent_yelp import state_to_vector

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--out",    type=str, default="artifacts/eval_yelp_fullpop.csv")
args = parser.parse_args()

DEVICE = torch.device(args.device)
STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM = 389, 384, 256
NUM_CANDIDATES, SLATE_SIZE            = 40, 10
INPUT_DIM                             = STATE_SIZE + EMBEDDING_DIM  # 773

# â”€â”€ DQN Network (identical to train_dqn_yelp.py) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class SlateQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 256), nn.ReLU(),
            nn.Linear(256, 128),       nn.ReLU(),
            nn.Linear(128, 1),
        )
    def forward(self, state, candidates):
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1).view(B * N, INPUT_DIM)
        return self.net(x).view(B, N)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# METRICS  (identical to evaluate_yelp.py â€” kept in sync)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CANDIDATE POOL  (identical to evaluate_yelp.py)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# EVALUATE ONE MODEL â€” FULL POPULATION
# Key difference: iterates ALL valid_user_ids, no random sampling
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def evaluate_model(label, model_type, ckpt_path, env, item_embeddings,
                   bpr_cache, sbert_cache, history_cache, avg_rating_cache, user_to_pos):
    print(f"\n  Evaluating: {label}")
    model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE) \
            if model_type == "kronos" else SlateQNetwork().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=False))
    model.eval()
    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
    slate_log = []

    # [FULLPOP] iterate ALL valid users â€” no rng sampling
    for uid in tqdm(list(env.valid_user_ids), desc=f"    {label}", leave=False):
        user_hist = history_cache.get(uid, [])
        if not user_hist: continue
        pool_ids, cand_embs = build_pool(uid, item_embeddings, bpr_cache, sbert_cache)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)
        so = UserState(uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(avg_rating_cache.get(uid, 3.5))
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]
        sv      = state_to_vector(so, env)
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            if model_type == "kronos":
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            else:
                q_vals  = model(state_t, cand_t)[0]
                top_idx = q_vals.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]
        slate_log.append({"model": label, "userId": uid, "slate": "|".join(map(str, slate))})
        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
        all_recs.update(slate)
    coverage = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0
    return {"model": label, "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
            "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
            "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
            "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
            "coverage": coverage}, slate_log

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# HEURISTIC BASELINES (MMR, DPP) â€” FULL POPULATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def evaluate_heuristic(label, heuristic_type, env, item_embeddings,
                       bpr_cache, sbert_cache, history_cache,
                       avg_rating_cache, user_to_pos, lam=0.5, theta=0.5):
    print(f"\n  Evaluating: {label}")
    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
    slate_log = []
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    # [FULLPOP] iterate ALL valid users â€” no rng sampling
    for uid in tqdm(list(env.valid_user_ids), desc=f"    {label}", leave=False):
        user_hist = history_cache.get(uid, [])
        if not user_hist: continue
        pool_ids, _ = build_pool(uid, item_embeddings, bpr_cache, sbert_cache)
        embs       = np.stack([get_emb(mid) for mid in pool_ids])
        norms      = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        embs_norm  = embs / norms
        rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)
        if heuristic_type == "mmr":
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: rel_scores[i])
                else:
                    sel_embs = embs_norm[selected]
                    scores   = [(1-lam)*rel_scores[i] - lam*float(np.max(embs_norm[i] @ sel_embs.T)) for i in remaining]
                    best     = remaining[int(np.argmax(scores))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]
        elif heuristic_type == "dpp":
            sim_matrix = embs_norm @ embs_norm.T
            np.fill_diagonal(sim_matrix, 1.0)
            q = rel_scores
            L = np.outer(q, q) * (theta * sim_matrix + (1-theta) * np.eye(len(pool_ids)))
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: L[i, i])
                else:
                    L_sel = L[np.ix_(selected, selected)]
                    try:    L_inv = np.linalg.inv(L_sel + 1e-6 * np.eye(len(selected)))
                    except: L_inv = np.linalg.pinv(L_sel)
                    gains = [max(L[i,i] - L[np.ix_([i], selected)][0] @ L_inv @ L[np.ix_([i], selected)][0], 0.0) for i in remaining]
                    best  = remaining[int(np.argmax(gains))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]
        slate_log.append({"model": label, "userId": uid, "slate": "|".join(map(str, slate))})
        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
        all_recs.update(slate)
    coverage = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0
    return {"model": label, "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
            "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
            "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
            "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
            "coverage": coverage}, slate_log

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
if __name__ == "__main__":
    print("=" * 70)
    print("  KRONOS â€” yelp CDs & VINYL â€” FULL POPULATION EVALUATION")
    print(f"  Device : {DEVICE}")
    print("=" * 70)

    print("\n[yelp] Loading environment and embeddings...")
    env = YelpSlateRecSimEnvironment()
    print(f"  Total valid users: {len(env.valid_user_ids):,}")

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
    print("All caches ready.")

    MODELS = [
        ("Kronos Full (Î»=0.5) â€” yelp", "kronos",
         "artifacts/models_kronos_yelp/generator_kronos_yelp_episode_20000.pth"),
        ("Pure AIRL (Î»=0.0) â€” yelp",   "kronos",
         "artifacts/models_airl_pure_yelp/airl_pure_episode_20000.pth"),
        ("Naive RL â€” yelp",             "kronos",
         "artifacts/models_naive_rl_yelp/naive_rl_episode20000.pth"),
        ("BC Baseline â€” yelp",           "kronos",
         "artifacts/models_bc_yelp/bc_baseline_agent_yelp.pth"),
        ("DQN â€” yelp",                  "dqn",
         "artifacts/models_dqn_yelp/dqn_episode20000.pth"),
    ]

    results, all_slates = [], []
    for label, mtype, ckpt in MODELS:
        if not os.path.exists(ckpt):
            print(f"  âš ï¸  Skipping {label} â€” checkpoint not found: {ckpt}")
            continue
        r, slate_log = evaluate_model(label, mtype, ckpt, env, item_embeddings,
                                      BPR_CACHE, SBERT_CACHE, HISTORY_CACHE,
                                      AVG_RATING_CACHE, user_to_pos)
        results.append(r); all_slates.extend(slate_log)

    for label, htype in [("MMR (Î»=0.5) â€” yelp", "mmr"), ("DPP (Î¸=0.5) â€” yelp", "dpp")]:
        r, slate_log = evaluate_heuristic(label, htype, env, item_embeddings,
                                          BPR_CACHE, SBERT_CACHE, HISTORY_CACHE,
                                          AVG_RATING_CACHE, user_to_pos)
        results.append(r); all_slates.extend(slate_log)

    print("\n" + "=" * 105)
    print(f"  {'Model':<40} {'NDCG@10':>10} {'ILD':>10} {'Î±-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 105)
    for r in results:
        print(f"  {r['model']:<40} {r['ndcg@10']:>9.4f}  {r['ild']:>9.4f}  "
              f"{r['alpha_ndcg']:>9.4f}  {r['hit_rate']:>9.4f}  {r['coverage']:>9.4f}")
    print("=" * 105)

    os.makedirs("artifacts", exist_ok=True)
    pd.DataFrame(all_slates).to_csv("artifacts/per_episode_slates_yelp_fullpop.csv", index=False)
    print("âœ… Slate log â†’ artifacts/per_episode_slates_yelp_fullpop.csv")
    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"âœ… Results  â†’ {args.out}")

