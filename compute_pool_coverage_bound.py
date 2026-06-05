#!/usr/bin/env python3
"""
compute_pool_coverage_bound.py

PURPOSE: Compute the candidate pool coverage upper bound for each dataset.
This answers Reviewer 4's #1 clarification question:
    "Please report the catalog coverage and diversity of the
     BPR+SBERT candidate pools themselves."

For each dataset, we compute:
  1. pool_union_coverage = |union of all 40-item pools| / |catalog|
  2. num_distinct_pools  = how many unique pool compositions exist
  3. theoretical_max_cov = (num_distinct_pools * 10) / |catalog|  [Proposition 1]

MEMORY OPTIMIZATION:
  - Does NOT load SentenceTransformer model (~500MB saved)
  - Uses precomputed embedding dict + torch cosine similarity directly
  - Processes one dataset at a time with gc.collect() between them

USAGE:
  python compute_pool_coverage_bound.py [--dataset ml1m|ml25m|yelp|all]
"""

import os
import sys
import gc
import argparse
import numpy as np
import pandas as pd
import joblib
import torch
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — paths and column names per dataset
# ══════════════════════════════════════════════════════════════════════════════
DATASETS = {
    "ml1m": {
        "train_path":     "data_ml1m/processed/train_df.csv",
        "test_path":      "data_ml1m/processed/test_df.csv",
        "bpr_model_path": "artifacts/ml1m_bpr_model.pkl",
        "bpr_map_path":   "artifacts/ml1m_bpr_dataset_mapping.pkl",
        "emb_path":       "artifacts/ml1m_movie_embeddings.pkl",
        "item_col":       "movieId",
    },
    "yelp": {
        "train_path":     "data/processed/yelp_train_df.csv",
        "test_path":      "data/processed/yelp_test_df.csv",
        "bpr_model_path": "artifacts/yelp_bpr_model.pkl",
        "bpr_map_path":   "artifacts/yelp_bpr_dataset_mapping.pkl",
        "emb_path":       "artifacts/yelp_item_embeddings.pkl",
        "item_col":       "itemId",
    },
    "ml25m": {
        "train_path":     "data/processed/train_df.csv",
        "test_path":      "data/processed/test_df.csv",
        "bpr_model_path": "artifacts/bpr_model.pkl",
        "bpr_map_path":   "artifacts/bpr_dataset_mapping.pkl",
        "emb_path":       "artifacts/movie_embeddings.pkl",
        "item_col":       "movieId",
    },
}

NUM_CANDIDATES = 40
SEED = 42


# ══════════════════════════════════════════════════════════════════════════════
# LIGHTWEIGHT SBERT DISCOVERY (no SentenceTransformer model needed)
# ══════════════════════════════════════════════════════════════════════════════
def sbert_discovery_lightweight(user_history_ids, emb_dict, all_ids, all_embs_tensor, n=20):
    """
    Replaces get_discovery_recommendations() without loading SentenceTransformer.
    Just computes cosine similarity between user profile and precomputed embeddings.
    """
    # Build user profile as mean of history embeddings
    history_embs = [emb_dict[mid] for mid in user_history_ids if mid in emb_dict]
    if not history_embs:
        return []

    user_profile = torch.mean(torch.stack(history_embs), dim=0)  # (384,)

    # Cosine similarity against all items
    cosine_scores = torch.nn.functional.cosine_similarity(
        user_profile.unsqueeze(0),  # (1, 384)
        all_embs_tensor,            # (N, 384)
        dim=1
    )  # (N,)

    top_k = min(n, len(all_ids))
    _, top_indices = torch.topk(cosine_scores, k=top_k)
    return [all_ids[i] for i in top_indices.tolist()]


# ══════════════════════════════════════════════════════════════════════════════
# BPR RECOMMENDATIONS (standalone, no module globals)
# ══════════════════════════════════════════════════════════════════════════════
def bpr_recommendations(user_id, bpr_model, user_map, item_ids_internal,
                        reverse_item_map, popularity_fallback, n=120):
    """Get BPR top-n for a user, with popularity fallback."""
    if user_id not in user_map:
        return popularity_fallback[:n]

    scores = bpr_model.predict(user_map[user_id], item_ids_internal)
    top_indices = np.argsort(-scores)[:n]
    return [reverse_item_map[item_ids_internal[i]] for i in top_indices]


# ══════════════════════════════════════════════════════════════════════════════
# POOL CONSTRUCTION (mirrors eval scripts exactly)
# ══════════════════════════════════════════════════════════════════════════════
def build_candidate_pool(bpr_recs, sbert_recs, pool_size=40):
    """
    Merges BPR and SBERT candidates into a deduplicated pool.
    Logic: BPR[:20] + SBERT[:20] + BPR[20:] padding, deduped, capped at pool_size.
    This mirrors the pool construction in all eval scripts exactly.
    """
    bpr_primary = bpr_recs[:20]
    bpr_padding = bpr_recs[20:]

    seen, pool = set(), []
    for mid in bpr_primary + sbert_recs + bpr_padding:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == pool_size:
            break

    # Pad with first item if not enough (same as eval scripts)
    while len(pool) < pool_size and len(pool) > 0:
        pool.append(pool[0])

    return pool


# ══════════════════════════════════════════════════════════════════════════════
# MAIN: EVALUATE ONE DATASET
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_dataset(name, config):
    print(f"\n{'='*70}")
    print(f"  DATASET: {name.upper()}")
    print(f"{'='*70}")

    item_col = config["item_col"]

    # --- Load train/test data ---
    if name == "yelp":
        dtype_dict = {"userId": str, item_col: str, "rating": np.float32}
    else:
        dtype_dict = {"userId": np.int32, item_col: np.int32, "rating": np.float32}

    print(f"  Loading train data: {config['train_path']}")
    train_df = pd.read_csv(
        config["train_path"],
        dtype=dtype_dict,
    )
    print(f"    Train rows: {len(train_df):,}")

    print(f"  Loading test data: {config['test_path']}")
    test_df = pd.read_csv(
        config["test_path"],
        dtype=dtype_dict,
    )
    print(f"    Test rows: {len(test_df):,}")

    # --- Catalog size (train ∪ test) ---
    catalog_items = set(train_df[item_col].unique()) | set(test_df[item_col].unique())
    catalog_size = len(catalog_items)
    print(f"    Catalog size (train∪test): {catalog_size:,}")

    # --- Valid user IDs (same logic as environment constructors) ---
    test_liked = test_df[test_df["rating"] >= 4.0].groupby("userId")[item_col].apply(set).to_dict()
    test_user_set = set(test_liked.keys())
    train_user_set = set(train_df["userId"].unique())
    valid_user_ids = sorted(list(train_user_set & test_user_set))
    print(f"    Valid eval users: {len(valid_user_ids):,}")

    # --- User histories (grouped) ---
    user_histories = train_df.sort_values("timestamp").groupby("userId")[item_col].apply(list).to_dict()

    # --- Free test_df memory (no longer needed) ---
    del test_df
    gc.collect()

    # --- Load BPR model + mapping ---
    print(f"  Loading BPR model: {config['bpr_model_path']}")
    bpr_model = joblib.load(config["bpr_model_path"])

    print(f"  Loading BPR mapping: {config['bpr_map_path']}")
    bpr_dataset = joblib.load(config["bpr_map_path"])

    mapping = bpr_dataset.mapping()
    if len(mapping) == 4:
        user_map, _, item_map, _ = mapping
    elif len(mapping) == 2:
        user_map, item_map = mapping
    else:
        raise ValueError(f"Unexpected mapping length: {len(mapping)}")

    item_ids_internal = list(item_map.values())
    reverse_item_map = {v: k for k, v in item_map.items()}

    # Popularity fallback
    popularity = train_df[item_col].value_counts().index.tolist()

    # --- Free train_df memory (we have user_histories already) ---
    del train_df
    gc.collect()

    # --- Load precomputed embeddings (NO SentenceTransformer model!) ---
    print(f"  Loading embeddings: {config['emb_path']}")
    emb_raw = joblib.load(config["emb_path"])
    emb_dict = {mid: torch.tensor(emb, dtype=torch.float32) for mid, emb in emb_raw.items()}
    del emb_raw
    gc.collect()

    all_item_ids_emb = list(emb_dict.keys())
    all_embs_tensor = torch.stack([emb_dict[mid] for mid in all_item_ids_emb])
    print(f"    Embedding tensor shape: {all_embs_tensor.shape}")

    # ── MAIN LOOP: Generate pools for all valid users ──────────────────────
    print(f"\n  Generating candidate pools for {len(valid_user_ids):,} users...")

    global_item_union = set()
    pool_hashes = set()  # track distinct pool compositions
    skipped = 0

    for uid in tqdm(valid_user_ids, desc=f"  {name} pools"):
        # Get user history
        user_hist = user_histories.get(uid, [])
        if not user_hist:
            skipped += 1
            continue

        # BPR top-120
        bpr_recs = bpr_recommendations(
            uid, bpr_model, user_map, item_ids_internal,
            reverse_item_map, popularity, n=120
        )

        # SBERT top-20 (using last 5 history items)
        sbert_recs = sbert_discovery_lightweight(
            user_hist[-5:], emb_dict, all_item_ids_emb, all_embs_tensor, n=20
        )

        # Build pool
        pool = build_candidate_pool(bpr_recs, sbert_recs, pool_size=NUM_CANDIDATES)

        # Track
        global_item_union.update(pool)
        pool_hash = tuple(sorted(pool))
        pool_hashes.add(pool_hash)

    # ── RESULTS ───────────────────────────────────────────────────────────
    pool_union_size = len(global_item_union)
    num_distinct_pools = len(pool_hashes)
    pool_coverage = pool_union_size / catalog_size
    theoretical_max_cov = (num_distinct_pools * 10) / catalog_size  # Prop 1 bound

    print(f"\n  {'─'*50}")
    print(f"  RESULTS: {name.upper()}")
    print(f"  {'─'*50}")
    print(f"  Catalog size:              {catalog_size:,}")
    print(f"  Valid eval users:          {len(valid_user_ids):,}")
    print(f"  Skipped (no history):      {skipped}")
    print(f"  Items in pool union:       {pool_union_size:,}")
    print(f"  Pool coverage upper bound: {pool_coverage:.4f} ({pool_coverage*100:.2f}%)")
    print(f"  Distinct pool compositions:{num_distinct_pools:,}")
    print(f"  Prop 1 bound (m*T/|I|):    {theoretical_max_cov:.4f} ({theoretical_max_cov*100:.2f}%)")
    print(f"  {'─'*50}")

    result = {
        "dataset": name,
        "catalog_size": catalog_size,
        "eval_users": len(valid_user_ids),
        "pool_union_items": pool_union_size,
        "pool_coverage_bound": round(pool_coverage, 6),
        "pool_coverage_pct": round(pool_coverage * 100, 2),
        "distinct_pools": num_distinct_pools,
        "prop1_bound": round(theoretical_max_cov, 6),
        "prop1_bound_pct": round(theoretical_max_cov * 100, 2),
    }

    # --- Cleanup memory for next dataset ---
    del bpr_model, bpr_dataset, emb_dict, all_embs_tensor
    gc.collect()

    return result


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute candidate pool coverage upper bound per dataset."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["ml1m", "ml25m", "yelp", "all"],
        help="Which dataset to evaluate (default: all, run in order ml1m → yelp → ml25m)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  CANDIDATE POOL COVERAGE UPPER BOUND")
    print("  Answers R4 Q1: What is the max coverage any model can achieve?")
    print("=" * 70)

    if args.dataset == "all":
        datasets_to_run = ["ml1m", "yelp", "ml25m"]  # smallest first
    else:
        datasets_to_run = [args.dataset]

    all_results = []
    for ds_name in datasets_to_run:
        config = DATASETS[ds_name]

        # Verify all files exist before starting
        missing = [
            p for key, p in config.items()
            if key.endswith("_path") and not os.path.exists(p)
        ]
        if missing:
            print(f"\n  ⚠️  Skipping {ds_name} — missing files:")
            for m in missing:
                print(f"      {m}")
            continue

        result = evaluate_dataset(ds_name, config)
        all_results.append(result)

    # ── FINAL SUMMARY ─────────────────────────────────────────────────────
    if all_results:
        print("\n" + "=" * 70)
        print("  SUMMARY: CANDIDATE POOL COVERAGE UPPER BOUNDS")
        print("=" * 70)

        df = pd.DataFrame(all_results)
        print(df.to_string(index=False))

        out_path = "artifacts/pool_coverage_bounds.csv"
        os.makedirs("artifacts", exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"\n  ✅ Saved → {out_path}")
        print("=" * 70)
