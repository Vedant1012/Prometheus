#!/usr/bin/env python3
"""
evaluate_sasrec_ml1m.py — Evaluate SASRec on MovieLens 1M (Full Population).

Follows the SAME evaluation protocol as evaluate_sasrec_ml25m.py:
- Same metrics (NDCG@10, ILD, Hit Rate, α-NDCG, Coverage)
- Same candidate pool construction (BPR top-20 + SBERT top-20)
- Full-population evaluation (all valid users in ML-1M)

Output: artifacts/eval_sasrec_ml1m.csv
        artifacts/per_episode_slates_sasrec_ml1m.csv
"""

import os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy import stats
import joblib

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
from src.baselines.sasrec import SASRec
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 384
NUM_CANDIDATES = 40
SLATE_SIZE = 10
MAX_SEQ_LEN = 50

# ── Metrics (identical to ML-25M version) ────────────────────────────────────
def ndcg_at_k(slate_ids, positives, k=10):
    dcg = sum(1.0 / np.log2(i + 2) for i, m in enumerate(slate_ids[:k]) if m in positives)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0

def ild(slate_ids, item_embeddings):
    embs = [item_embeddings[m] for m in slate_ids if m in item_embeddings]
    if len(embs) < 2: return 0.0
    embs = np.array(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs = embs / norms
    sim = embs @ embs.T
    n = len(embs)
    return float(1.0 - (sim.sum() - n) / (n * (n - 1)))

def alpha_ndcg(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives: return 0.0
    slate = slate[:k]
    zero = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    def ge(m):
        v = item_embeddings.get(m, zero)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    dcg, seen = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            ie = ge(item)
            inorm = np.linalg.norm(ie) + 1e-9
            novelty = 1.0 if not seen else (1 - alpha) ** sum(
                float(np.dot(ie, e) / (inorm * (np.linalg.norm(e) + 1e-9))) > 0.5 for e in seen
            )
            dcg += novelty / np.log2(rank + 2)
            seen.append(ie)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  SASRec EVALUATION — MOVIELENS 1M (Full Population)")
    print("=" * 70)

    # Load environment (ML-1M)
    env = SlateRecSimEnvironmentML1M()

    # Load ML-1M SBERT embeddings (joblib — consistent with all other eval scripts)
    sbert_raw = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
    item_embeddings = {
        mid: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for mid, v in sbert_raw.items()
    }
    print(f"  ML-1M embeddings loaded: {len(item_embeddings):,} items")

    # Build test positives
    user_to_pos = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["movieId"].apply(set).to_dict()

    # Load SASRec model
    sasrec_map = joblib.load("artifacts/models_sasrec_ml1m/sasrec_ml1m_item_map.pkl")
    item_to_idx = sasrec_map["item_to_idx"]
    num_items = sasrec_map["num_items"]

    model = SASRec(
        num_items=num_items, max_seq_len=MAX_SEQ_LEN,
        hidden_dim=128, num_heads=2, num_blocks=2, dropout=0.0,
    ).to(DEVICE)
    model.load_state_dict(torch.load(
        "artifacts/models_sasrec_ml1m/sasrec_ml1m.pth",
        map_location=DEVICE, weights_only=False,
    ))
    model.eval()
    print(f"  SASRec loaded: {num_items:,} items")

    # Build caches (using ML-1M candidate generators)
    HISTORY_CACHE = env.train_df.sort_values("timestamp").groupby("userId")["movieId"].apply(list).to_dict()

    # Build BPR cache using ML-1M BPR
    user_ids = env.train_df["userId"].unique()
    BPR_CACHE = {}
    print("  Building BPR cache...")
    for uid in tqdm(user_ids, desc="BPR cache"):
        recs = get_precision_recommendations(uid, n=120)
        BPR_CACHE[uid] = recs if recs else []

    SBERT_CACHE = {}
    print("  Building SBERT cache...")
    for uid in tqdm(user_ids, desc="SBERT cache"):
        hist = HISTORY_CACHE.get(uid, [])
        SBERT_CACHE[uid] = get_discovery_recommendations(hist[-5:], n=20) if hist else []

    def build_pool(uid):
        bpr = BPR_CACHE.get(uid, [])
        sbert = SBERT_CACHE.get(uid, [])
        seen, pool = set(), []
        for m in bpr[:20] + sbert + bpr[20:]:
            if m not in seen:
                seen.add(m); pool.append(m)
            if len(pool) == NUM_CANDIDATES: break
        while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
        return pool

    ndcgs, ilds, hits, alpha_ndcgs = [], [], [], []
    all_recs = set()
    slate_rows = []

    # Full-population eval — use env.valid_user_ids (same set as all other evals)
    print(f"  Evaluating {len(env.valid_user_ids):,} users...")

    for uid in tqdm(env.valid_user_ids, desc="Evaluating SASRec"):
        hist = HISTORY_CACHE.get(uid, [])
        if not hist: continue

        pool_ids = build_pool(uid)

        # Convert user history to SASRec indices
        seq = [item_to_idx.get(iid, 0) for iid in hist[-MAX_SEQ_LEN:]]
        padded = [0] * (MAX_SEQ_LEN - len(seq)) + seq
        input_tensor = torch.LongTensor([padded]).to(DEVICE)

        # Convert candidate pool to SASRec indices
        cand_indices = [item_to_idx.get(iid, 0) for iid in pool_ids]
        cand_tensor = torch.LongTensor([cand_indices]).to(DEVICE)

        with torch.no_grad():
            scores = model.predict(input_tensor, cand_tensor)
            top_indices = scores[0].argsort(descending=True)[:SLATE_SIZE].tolist()

        slate = [pool_ids[i] for i in top_indices]
        positives = user_to_pos.get(uid, set())

        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg(slate, positives, item_embeddings))
        all_recs.update(slate)

        slate_rows.append({
            "model": "SASRec — ML1M",
            "userId": uid,
            "slate": "|".join(str(s) for s in slate),
        })

    cov = len(all_recs) / len(item_embeddings)

    print("\n" + "=" * 90)
    print(f"  {'Model':<30} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 90)
    print(f"  {'SASRec — ML1M':<30} {np.mean(ndcgs):>9.4f}  {np.mean(ilds):>9.4f}  "
          f"{np.mean(alpha_ndcgs):>9.4f}  {np.mean(hits):>9.4f}  {cov:>9.4f}")
    print("=" * 90)

    os.makedirs("artifacts", exist_ok=True)
    result_df = pd.DataFrame([{
        "model": "SASRec — ML1M",
        "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
        "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
        "alpha_ndcg": float(np.mean(alpha_ndcgs)),
        "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
        "coverage": cov,
    }])
    result_df.to_csv("artifacts/eval_sasrec_ml1m.csv", index=False)

    slate_df = pd.DataFrame(slate_rows)
    slate_df.to_csv("artifacts/per_episode_slates_sasrec_ml1m.csv", index=False)

    print(f"  ✅ Results → artifacts/eval_sasrec_ml1m.csv")
    print(f"  ✅ Slates  → artifacts/per_episode_slates_sasrec_ml1m.csv")


if __name__ == "__main__":
    main()
