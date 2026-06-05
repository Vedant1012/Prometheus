#!/usr/bin/env python3
"""
evaluate_pdpp_ml1m.py — Evaluate PDPP on ML-1M (full population).

Uses the same pool construction, state vector, and metric functions
as evaluate_fullpop.py for perfect alignment with other ML-1M baselines.

Output: artifacts/eval_pdpp_ml1m.csv
"""

import os, sys
import numpy as np
import pandas as pd
import torch
import joblib
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.imitation_learning.pdpp import PDPPModel, EMBEDDING_DIM, NUM_CANDIDATES
from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# Import state_to_vector from the ML-1M composition agent
from train_composition_agent import state_to_vector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SLATE_SIZE = 10
STATE_SIZE = 389
HIDDEN_DIM = 256


# ── Metrics (identical to evaluate_fullpop.py) ───────────────────────────────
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


# ── Pool Builder (matches evaluate_fullpop.py exactly) ───────────────────────
def build_pool(uid, user_hist, movie_embeddings):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all  = get_precision_recommendations(uid, n=120) or []
    sbert_c  = get_discovery_recommendations(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    if not pool: pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    def _get_emb(mid):
        v = movie_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  EVALUATING PDPP ON ML-1M (FULL POPULATION)")
    print("=" * 70)

    env = SlateRecSimEnvironmentML1M()
    print(f"  Valid users: {len(env.valid_user_ids):,}")

    # Embeddings: exact same source as evaluate_fullpop.py line 405
    movie_emb_raw = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
    movie_embeddings = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in movie_emb_raw.items()
    }

    user_to_pos = (
        env.test_df[env.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # Load PDPP model
    ckpt_path = 'artifacts/pdpp_ml1m_best.pt'
    if not os.path.exists(ckpt_path):
        print(f"Error: {ckpt_path} not found. Run train_pdpp_ml1m.py first.")
        sys.exit(1)

    model = PDPPModel(hidden_dim=128).to(DEVICE)
    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if "model_state" in sd:
        sd = sd["model_state"]
    model.load_state_dict(sd)
    model.eval()
    print(f"  ✅ PDPP loaded from {ckpt_path}")

    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()

    for uid in tqdm(list(env.valid_user_ids), desc="Evaluating PDPP ML-1M"):
        uid = int(uid)
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist: continue

        pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)

        so = UserState(uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        sv      = state_to_vector(so, env)
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices = model.choose_actions(
                state_t.squeeze(0), cand_t.squeeze(0), deterministic=True
            )
            slate = [pool_ids[i] for i in action_indices]

        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, movie_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, movie_embeddings))
        all_recs.update(slate)

    coverage = len(all_recs) / len(movie_embeddings) if movie_embeddings else 0.0

    print("\n" + "=" * 90)
    print(f"  {'Model':<35} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 90)
    print(f"  {'PDPP — ML-1M':<35} {np.mean(ndcgs):>9.4f}  {np.mean(ilds):>9.4f}  "
          f"{np.mean(alpha_ndcgs):>9.4f}  {np.mean(hits):>9.4f}  {coverage:>9.4f}")
    print("=" * 90)

    os.makedirs("artifacts", exist_ok=True)
    result_df = pd.DataFrame([{
        "model": "PDPP — ML-1M",
        "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
        "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
        "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
        "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
        "coverage": coverage,
    }])
    result_df.to_csv("artifacts/eval_pdpp_ml1m.csv", index=False)
    print(f"  ✅ Results → artifacts/eval_pdpp_ml1m.csv")

if __name__ == "__main__":
    main()
