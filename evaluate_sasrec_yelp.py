#!/usr/bin/env python3
"""
evaluate_sasrec_yelp.py — Evaluate SASRec on Yelp using the SAME protocol as all other models.

Key: SASRec scores items from the SAME 40-item candidate pool as Kronos/DQN/MMR/DPP.
This ensures a fair apple-to-apple comparison.

Output appended to: artifacts/per_episode_slates_yelp_fullpop.csv  (if exists)
Standalone output:  artifacts/eval_sasrec_yelp.csv
"""

import os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy import stats
import joblib

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment
from src.baselines.sasrec import SASRec
from src.utils.candidate_generators_yelp import (
    _load_sbert_model_and_embeddings,
    _load_bpr_components,
    get_discovery_recommendations,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 384
NUM_CANDIDATES = 40
SLATE_SIZE = 10
MAX_SEQ_LEN = 50

# ── Metrics ──────────────────────────────────────────────────────────────────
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
    print("  SASRec EVALUATION — YELP (Full Population)")
    print("=" * 70)

    # Load environment
    env = YelpSlateRecSimEnvironment()
    _, sbert_raw, _, _ = _load_sbert_model_and_embeddings()
    item_embeddings = {
        mid: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for mid, v in sbert_raw.items()
    }
    user_to_pos = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["itemId"].apply(set).to_dict()

    # Load SASRec model and mapping
    sasrec_map = joblib.load("artifacts/models_sasrec_yelp/sasrec_yelp_item_map.pkl")
    item_to_idx = sasrec_map["item_to_idx"]
    idx_to_item = sasrec_map["idx_to_item"]
    num_items = sasrec_map["num_items"]

    model = SASRec(
        num_items=num_items, max_seq_len=MAX_SEQ_LEN,
        hidden_dim=128, num_heads=2, num_blocks=2, dropout=0.0,
    ).to(DEVICE)
    model.load_state_dict(torch.load(
        "artifacts/models_sasrec_yelp/sasrec_yelp.pth",
        map_location=DEVICE, weights_only=False,
    ))
    model.eval()
    print(f"  SASRec loaded: {num_items:,} items")

    # Build caches
    HISTORY_CACHE = env.train_df.sort_values("timestamp").groupby("userId")["itemId"].apply(list).to_dict()

    user_ids = env.train_df["userId"].unique()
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
    SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE.get(uid, [])[-5:], n=20)
                   for uid in tqdm(user_ids, desc="SBERT cache")}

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

    # Evaluate
    ndcgs, ilds, hits, alpha_ndcgs = [], [], [], []
    all_recs = set()
    slate_rows = []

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
            scores = model.predict(input_tensor, cand_tensor)  # (1, 40)
            top_indices = scores[0].argsort(descending=True)[:SLATE_SIZE].tolist()

        slate = [pool_ids[i] for i in top_indices]
        positives = user_to_pos.get(uid, set())

        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, item_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg(slate, positives, item_embeddings))
        all_recs.update(slate)

        slate_rows.append({
            "model": "SASRec — Yelp",
            "userId": uid,
            "slate": "|".join(str(s) for s in slate),
        })

    cov = len(all_recs) / len(item_embeddings)

    print("\n" + "=" * 90)
    print(f"  {'Model':<30} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 90)
    print(f"  {'SASRec — Yelp':<30} {np.mean(ndcgs):>9.4f}  {np.mean(ilds):>9.4f}  "
          f"{np.mean(alpha_ndcgs):>9.4f}  {np.mean(hits):>9.4f}  {cov:>9.4f}")
    print("=" * 90)

    # Save results
    os.makedirs("artifacts", exist_ok=True)
    result_df = pd.DataFrame([{
        "model": "SASRec — Yelp",
        "ndcg@10": float(np.mean(ndcgs)),
        "ndcg_se": float(stats.sem(ndcgs)),
        "ild": float(np.mean(ilds)),
        "ild_se": float(stats.sem(ilds)),
        "alpha_ndcg": float(np.mean(alpha_ndcgs)),
        "hit_rate": float(np.mean(hits)),
        "hit_se": float(stats.sem(hits)),
        "coverage": cov,
    }])
    result_df.to_csv("artifacts/eval_sasrec_yelp.csv", index=False)

    # Save slates for serendipity calculation
    slate_df = pd.DataFrame(slate_rows)
    slate_df.to_csv("artifacts/per_episode_slates_sasrec_yelp.csv", index=False)

    # Also append to the main fullpop slate file if it exists
    fullpop_path = "artifacts/per_episode_slates_yelp_fullpop.csv"
    if os.path.exists(fullpop_path):
        existing = pd.read_csv(fullpop_path)
        # Remove any existing SASRec rows
        existing = existing[existing["model"] != "SASRec — Yelp"]
        combined = pd.concat([existing, slate_df], ignore_index=True)
        combined.to_csv(fullpop_path, index=False)
        print(f"  ✅ Appended SASRec slates to {fullpop_path}")

    print(f"  ✅ Results → artifacts/eval_sasrec_yelp.csv")
    print(f"  ✅ Slates → artifacts/per_episode_slates_sasrec_yelp.csv")


if __name__ == "__main__":
    main()
