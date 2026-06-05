#!/usr/bin/env python3
"""
sweep_heuristics.py - Standalone script to sweep hyperparameters for MMR and DPP heuristics.
Sweeps λ ∈ {0.3, 0.5, 0.7, 0.9} for MMR and θ ∈ {0.3, 0.5, 0.7, 0.9} for DPP.
Runs over ML-1M, Yelp, and ML-25M full populations.
Saves results to artifacts/eval_heuristics_lambda_sweep.csv.
"""

import os
import sys
import gc
import joblib
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())

# ── METRICS ──────────────────────────────────────────────────────────────────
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
    sim_matrix = embs @ embs.T
    n = len(embs)
    total_sim = (sim_matrix.sum() - n) / (n * (n - 1))
    return float(1.0 - total_sim)

def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives: return 0.0
    slate = slate[:k]
    zero_vec = np.zeros(384, dtype=np.float32)
    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    dcg, seen_embs = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            item_emb = get_emb(item)
            item_norm = np.linalg.norm(item_emb) + 1e-9
            if not seen_embs:
                novelty = 1.0
            else:
                sims = [float(np.dot(item_emb, e) / (item_norm * (np.linalg.norm(e) + 1e-9))) for e in seen_embs]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)
            dcg += novelty / np.log2(rank + 2)
            seen_embs.append(item_emb)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0

# ── HEURISTICS Slate Generation ─────────────────────────────────────────────
def run_mmr(pool_ids, embs_norm, rel_scores, lam, slate_size=10):
    selected, remaining = [], list(range(len(pool_ids)))
    for _ in range(slate_size):
        if not remaining: break
        if not selected:
            best = max(remaining, key=lambda i: rel_scores[i])
        else:
            sel_embs = embs_norm[selected]
            scores = [(1 - lam) * rel_scores[i] - lam * float(np.max(embs_norm[i] @ sel_embs.T)) for i in remaining]
            best = remaining[int(np.argmax(scores))]
        selected.append(best); remaining.remove(best)
    return [pool_ids[i] for i in selected]

def run_dpp(pool_ids, embs_norm, rel_scores, theta, slate_size=10):
    sim_matrix = embs_norm @ embs_norm.T
    np.fill_diagonal(sim_matrix, 1.0)
    q = rel_scores
    L = np.outer(q, q) * (theta * sim_matrix + (1 - theta) * np.eye(len(pool_ids)))
    selected, remaining = [], list(range(len(pool_ids)))
    for _ in range(slate_size):
        if not remaining: break
        if not selected:
            best = max(remaining, key=lambda i: L[i, i])
        else:
            L_sel = L[np.ix_(selected, selected)]
            try: L_inv = np.linalg.inv(L_sel + 1e-6 * np.eye(len(selected)))
            except: L_inv = np.linalg.pinv(L_sel)
            gains = [max(L[i,i] - L[np.ix_([i], selected)][0] @ L_inv @ L[np.ix_([i], selected)][0], 0.0) for i in remaining]
            best = remaining[int(np.argmax(gains))]
        selected.append(best); remaining.remove(best)
    return [pool_ids[i] for i in selected]

# ── POOL BUILDER ─────────────────────────────────────────────────────────────
def build_pool(uid, item_embeddings, bpr_cache, sbert_cache, num_candidates=40):
    zero_vec = np.zeros(384, dtype=np.float32)
    bpr_all  = bpr_cache.get(uid, [])
    sbert_c  = sbert_cache.get(uid, [])
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == num_candidates:
            break
    while len(pool) < num_candidates and pool:
        pool.append(pool[0])
    if not pool:
        pool = list(item_embeddings.keys())[:num_candidates]

    def _get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    embs = np.stack([_get_emb(mid) for mid in pool])
    return pool, embs

# ── SWEEP DATASET RUNNER ─────────────────────────────────────────────────────
def run_dataset_sweep(dataset_name, env, item_embeddings, bpr_cache, sbert_cache, history_cache, user_to_pos):
    print(f"\nEvaluating sweep on {dataset_name} full population ({len(env.valid_user_ids):,} users)...")
    
    # Precompute candidate pools, embs_norm, and rel_scores for all valid users
    print("Pre-building candidate pools and normalizing embeddings...")
    user_pools = {}
    valid_uids = list(env.valid_user_ids)
    for uid in tqdm(valid_uids, desc="Pool building", leave=False):
        try: uid = int(uid)
        except ValueError: pass
        user_hist = history_cache.get(uid, [])
        if not user_hist: continue
        pool_ids, embs = build_pool(uid, item_embeddings, bpr_cache, sbert_cache)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        embs_norm = embs / norms
        rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)
        user_pools[uid] = (pool_ids, embs_norm, rel_scores)

    results = []

    # MMR Sweep
    for lam in [0.3, 0.5, 0.7, 0.9]:
        label = f"MMR (λ={lam}) — {dataset_name}"
        print(f"  Running MMR λ={lam}...")
        ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
        for uid in tqdm(valid_uids, desc=f"MMR λ={lam}", leave=False):
            try: uid = int(uid)
            except ValueError: pass
            if uid not in user_pools: continue
            pool_ids, embs_norm, rel_scores = user_pools[uid]
            slate = run_mmr(pool_ids, embs_norm, rel_scores, lam)
            positives = user_to_pos.get(uid, set())
            ndcgs.append(ndcg_at_k(slate, positives))
            ilds.append(ild(slate, item_embeddings))
            hits.append(1.0 if any(m in positives for m in slate) else 0.0)
            alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
            all_recs.update(slate)
        cov = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0
        results.append({
            "model": label, "dataset": dataset_name, "heuristic": "MMR", "param": lam,
            "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
            "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
            "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
            "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
            "coverage": cov
        })

    # DPP Sweep
    for theta in [0.3, 0.5, 0.7, 0.9]:
        label = f"DPP (θ={theta}) — {dataset_name}"
        print(f"  Running DPP θ={theta}...")
        ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
        for uid in tqdm(valid_uids, desc=f"DPP θ={theta}", leave=False):
            try: uid = int(uid)
            except ValueError: pass
            if uid not in user_pools: continue
            pool_ids, embs_norm, rel_scores = user_pools[uid]
            slate = run_dpp(pool_ids, embs_norm, rel_scores, theta)
            positives = user_to_pos.get(uid, set())
            ndcgs.append(ndcg_at_k(slate, positives))
            ilds.append(ild(slate, item_embeddings))
            hits.append(1.0 if any(m in positives for m in slate) else 0.0)
            alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, item_embeddings))
            all_recs.update(slate)
        cov = len(all_recs) / len(item_embeddings) if item_embeddings else 0.0
        results.append({
            "model": label, "dataset": dataset_name, "heuristic": "DPP", "param": theta,
            "ndcg@10": float(np.mean(ndcgs)), "ndcg_se": float(stats.sem(ndcgs)),
            "ild": float(np.mean(ilds)), "ild_se": float(stats.sem(ilds)),
            "hit_rate": float(np.mean(hits)), "hit_se": float(stats.sem(hits)),
            "alpha_ndcg": float(np.mean(alpha_ndcgs)), "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),
            "coverage": cov
        })

    return results

if __name__ == "__main__":
    print("=" * 80)
    print("  HEURISTICS SWEEP — ML-1M, YELP, ML-25M")
    print("=" * 80)
    os.makedirs("artifacts", exist_ok=True)
    all_results = []

    # ── 1. MOVIELENS-1M ──────────────────────────────────────────────────────
    try:
        from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
        from src.utils.candidate_generators_ml1m import (
            get_precision_recommendations as bpr_1m,
            get_discovery_recommendations as sbert_1m,
            _load_sbert_model_and_embeddings as load_sbert_1m,
        )
        print("\n[ML-1M] Loading environment...")
        env_1m = SlateRecSimEnvironmentML1M()
        load_sbert_1m()
        raw_1m = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
        movie_emb_1m = {
            k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
            for k, v in raw_1m.items()
        }
        user_to_pos_1m = env_1m.test_df[env_1m.test_df["rating"] >= 4.0].groupby("userId")["movieId"].apply(set).to_dict()
        HISTORY_1M = env_1m.train_df.groupby("userId")["movieId"].apply(list).to_dict()
        
        # Pre-caching candidate generator lookups
        print("Caching BPR and SBERT lookups for ML-1M...")
        uids_1m = env_1m.train_df["userId"].unique()
        BPR_CACHE_1M = {}
        for uid in tqdm(uids_1m, desc="ML-1M BPR cache", leave=False):
            BPR_CACHE_1M[uid] = bpr_1m(uid, n=120) or []
        SBERT_CACHE_1M = {}
        for uid in tqdm(uids_1m, desc="ML-1M SBERT cache", leave=False):
            SBERT_CACHE_1M[uid] = sbert_1m(HISTORY_1M[uid][-5:], n=20) or []
            
        r_1m = run_dataset_sweep("ML-1M", env_1m, movie_emb_1m, BPR_CACHE_1M, SBERT_CACHE_1M, HISTORY_1M, user_to_pos_1m)
        all_results.extend(r_1m)
        
        # Cleanup
        del env_1m, raw_1m, movie_emb_1m, BPR_CACHE_1M, SBERT_CACHE_1M, HISTORY_1M, user_to_pos_1m
        gc.collect()
    except Exception as e:
        print(f"❌ Error during ML-1M Sweep: {e}")

    # ── 2. YELP ──────────────────────────────────────────────────────────────
    try:
        from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment
        from src.utils.candidate_generators_yelp import (
            _load_sbert_model_and_embeddings as load_sbert_yelp,
            _load_bpr_components as load_bpr_yelp,
            get_discovery_recommendations as sbert_yelp,
        )
        print("\n[Yelp] Loading environment...")
        env_yelp = YelpSlateRecSimEnvironment()
        _, sbert_raw, _, _ = load_sbert_yelp()
        movie_emb_yelp = {
            k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
            for k, v in sbert_raw.items()
        }
        user_to_pos_yelp = env_yelp.test_df[env_yelp.test_df["rating"] >= 4.0].groupby("userId")["itemId"].apply(set).to_dict()
        HISTORY_YELP = env_yelp.train_df.groupby("userId")["itemId"].apply(list).to_dict()
        
        print("Caching BPR and SBERT lookups for Yelp...")
        uids_yelp = env_yelp.train_df["userId"].unique()
        _bpr_model, _bpr_dataset = load_bpr_yelp()
        _u_map, _, _i_map, _ = _bpr_dataset.mapping()
        _rev_i = {v: k for k, v in _i_map.items()}
        _all_i = list(_i_map.values())
        BPR_CACHE_YELP = {}
        for uid in tqdm(uids_yelp, desc="Yelp BPR cache", leave=False):
            if uid in _u_map:
                BPR_CACHE_YELP[uid] = [_rev_i[i] for i in np.argsort(-_bpr_model.predict(_u_map[uid], _all_i))[:120]]
            else:
                BPR_CACHE_YELP[uid] = []
        SBERT_CACHE_YELP = {}
        for uid in tqdm(uids_yelp, desc="Yelp SBERT cache", leave=False):
            SBERT_CACHE_YELP[uid] = sbert_yelp(HISTORY_YELP[uid][-5:], n=20) or []
            
        r_yelp = run_dataset_sweep("Yelp", env_yelp, movie_emb_yelp, BPR_CACHE_YELP, SBERT_CACHE_YELP, HISTORY_YELP, user_to_pos_yelp)
        all_results.extend(r_yelp)
        
        # Cleanup
        del env_yelp, sbert_raw, movie_emb_yelp, BPR_CACHE_YELP, SBERT_CACHE_YELP, HISTORY_YELP, user_to_pos_yelp
        gc.collect()
    except Exception as e:
        print(f"❌ Error during Yelp Sweep: {e}")

    # ── 3. MOVIELENS-25M ─────────────────────────────────────────────────────
    try:
        from src.environments.slate_env import SlateRecSimEnvironment as SlateRecSimEnvironment25M
        from src.utils.candidate_generators import (
            get_precision_recommendations as bpr_25m,
            get_discovery_recommendations as sbert_25m,
            _load_sbert_model_and_embeddings as load_sbert_25m,
        )
        print("\n[ML-25M] Loading environment...")
        env_25m = SlateRecSimEnvironment25M()
        load_sbert_25m()
        raw_25m = joblib.load("artifacts/movie_embeddings.pkl")
        movie_emb_25m = {
            k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
            for k, v in raw_25m.items()
        }
        user_to_pos_25m = env_25m.test_df[env_25m.test_df["rating"] >= 4.0].groupby("userId")["movieId"].apply(set).to_dict()
        HISTORY_25M = env_25m.train_df.groupby("userId")["movieId"].apply(list).to_dict()
        
        # Pre-caching candidate generator lookups
        print("Caching BPR and SBERT lookups for ML-25M...")
        uids_25m = env_25m.train_df["userId"].unique()
        BPR_CACHE_25M = {}
        for uid in tqdm(uids_25m, desc="ML-25M BPR cache", leave=False):
            BPR_CACHE_25M[uid] = bpr_25m(uid, n=120) or []
        SBERT_CACHE_25M = {}
        for uid in tqdm(uids_25m, desc="ML-25M SBERT cache", leave=False):
            SBERT_CACHE_25M[uid] = sbert_25m(HISTORY_25M[uid][-5:], n=20) or []
            
        r_25m = run_dataset_sweep("ML-25M", env_25m, movie_emb_25m, BPR_CACHE_25M, SBERT_CACHE_25M, HISTORY_25M, user_to_pos_25m)
        all_results.extend(r_25m)
        
        # Cleanup
        del env_25m, raw_25m, movie_emb_25m, BPR_CACHE_25M, SBERT_CACHE_25M, HISTORY_25M, user_to_pos_25m
        gc.collect()
    except Exception as e:
        print(f"❌ Error during ML-25M Sweep: {e}")

    # ── SAVE RESULTS ─────────────────────────────────────────────────────────
    df = pd.DataFrame(all_results)
    df.to_csv("artifacts/eval_heuristics_lambda_sweep.csv", index=False)
    print("\n" + "=" * 80)
    print("✅ Successfully saved sweep results to artifacts/eval_heuristics_lambda_sweep.csv")
    print("=" * 80)
    print(df[["model", "ndcg@10", "ild", "alpha_ndcg", "coverage"]])
    print("=" * 80)
