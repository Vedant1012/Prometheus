#!/usr/bin/env python3
"""
test_option_c.py — Decision gate: does existing Kronos handle diverse pools better than MMR?

Pool composition (still 40 items):
  - 10 BPR (precision/popular)
  - 10 SBERT (content discovery)
  - 20 random long-tail items (popularity-stratified from bottom 80% of catalog)

Compares existing Kronos λ=0.50 (trained on standard 40-item pools) vs MMR
on this new diverse pool. No retraining needed.
"""
import os, sys, joblib
import numpy as np
import torch
from tqdm import tqdm
from scipy import stats
from collections import Counter

sys.path.insert(0, os.getcwd())
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import (
    get_precision_recommendations as bpr_fn,
    get_discovery_recommendations as sbert_fn,
)
from train_composition_agent import state_to_vector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM = 389, 384, 256
NUM_CANDIDATES, SLATE_SIZE = 40, 10

# --- Build popularity index for long-tail sampling ---
def build_popularity_index(train_df, movie_emb):
    """Rank items by popularity (interaction count). Return bottom-80% as long-tail."""
    counts = train_df['movieId'].value_counts()
    # Only include items that have embeddings
    counts = counts[counts.index.isin(movie_emb.keys())]
    # Sort ascending (least popular first)
    counts_sorted = counts.sort_values(ascending=True)
    # Bottom 80% by count = long tail
    cutoff = int(len(counts_sorted) * 0.8)
    long_tail_ids = counts_sorted.index[:cutoff].tolist()
    return long_tail_ids


def build_diverse_pool(uid, user_hist, movie_emb, long_tail_ids, rng):
    """Build 40-item pool: 10 BPR + 10 SBERT + 20 random long-tail."""
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    
    # 10 BPR (precision)
    bpr_items = bpr_fn(uid, n=20) or []
    # 10 SBERT (content discovery)
    sbert_items = sbert_fn(user_hist[-5:], n=20) or []
    
    seen, pool = set(), []
    
    # Add top-10 BPR
    for mid in bpr_items:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == 10:
            break
    
    # Add top-10 SBERT
    for mid in sbert_items:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == 20:
            break
    
    # Add 20 random long-tail items
    lt_candidates = [mid for mid in long_tail_ids if mid not in seen]
    if len(lt_candidates) >= 20:
        lt_sample = rng.choice(lt_candidates, size=20, replace=False).tolist()
    else:
        lt_sample = lt_candidates
    
    for mid in lt_sample:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break
    
    # Pad if needed
    while len(pool) < NUM_CANDIDATES and pool:
        pool.append(pool[0])
    
    def _get_emb(mid):
        v = movie_emb.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    
    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs


def build_standard_pool(uid, user_hist, movie_emb):
    """Standard 40-item pool (20 BPR + 20 SBERT) for control comparison."""
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break
    while len(pool) < NUM_CANDIDATES and pool:
        pool.append(pool[0])
    
    def _get_emb(mid):
        v = movie_emb.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    
    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs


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


def eval_mmr(pool_ids, embs, lam=0.5):
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs_norm = embs / norms
    rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)
    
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


def eval_kronos(model, pool_ids, cand_embs, state_t):
    cand_t = cand_embs.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
        slate = [pool_ids[i] for i in action_indices[0].tolist()]
    return slate


# Load genre mapping for genre concentration
movies_df = None
genre_map = {}


def per_slate_genre_conc(slate):
    all_genres = [genre_map.get(mid, set()) for mid in slate]
    genre_counts = Counter()
    for gset in all_genres:
        for g in gset:
            genre_counts[g] += 1
    if genre_counts:
        return max(genre_counts.values()) / len(slate)
    return 0.0


if __name__ == "__main__":
    import pandas as pd
    
    print("Loading environment...")
    env = SlateRecSimEnvironment()
    movie_emb = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                 for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}
    
    # Genre map
    movies_df = pd.read_csv('artifacts/movies.csv')
    for _, row in movies_df.iterrows():
        genre_map[row['movieId']] = set(row['genres'].split('|')) if pd.notna(row['genres']) else set()
    
    # Build long-tail index
    long_tail_ids = build_popularity_index(env.train_df, movie_emb)
    print(f"Long-tail catalog: {len(long_tail_ids)} items (bottom 80% by popularity)")
    
    # Load Kronos model
    model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    ckpt = "artifacts/models_act3_kronos_ml25m_lambda050/generator_kronos_episode_20000.pth"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"Loaded Kronos from {ckpt}")
    
    # User-to-positive mapping
    user_to_pos = {}
    for _, row in env.test_df.iterrows():
        user_to_pos.setdefault(row['userId'], set()).add(row['movieId'])
    
    rng = np.random.default_rng(seed=42)
    N_EPISODES = 500
    sampled_users = [int(rng.choice(env.valid_user_ids)) for _ in range(N_EPISODES)]
    
    # Separate RNG for long-tail sampling (deterministic)
    lt_rng = np.random.default_rng(seed=123)
    
    results = {}
    
    for pool_type in ["standard", "diverse"]:
        for system in ["MMR", "Kronos"]:
            label = f"{system} ({pool_type} pool)"
            ndcgs, ilds, hits, genre_concs, all_recs = [], [], [], [], set()
            recall_hits = 0
            
            for uid in tqdm(sampled_users, desc=label):
                user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
                user_hist = user_data["movieId"].tolist()
                if not user_hist:
                    continue
                
                if pool_type == "diverse":
                    pool_ids, cand_embs = build_diverse_pool(uid, user_hist, movie_emb, long_tail_ids, lt_rng)
                else:
                    pool_ids, cand_embs = build_standard_pool(uid, user_hist, movie_emb)
                
                positives = user_to_pos.get(uid, set())
                if any(p in pool_ids for p in positives):
                    recall_hits += 1
                
                if system == "MMR":
                    embs_np = cand_embs.numpy()
                    slate = eval_mmr(pool_ids, embs_np)
                else:
                    so = UserState(uid)
                    so.rating_count = len(user_hist)
                    so.avg_rating = float(user_data["rating"].mean())
                    so.session_length = 0
                    so.time_since_last = 0.0
                    so.genre_diversity = 0.0
                    so.recent_history_ids = user_hist[-5:]
                    state_t = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(DEVICE)
                    slate = eval_kronos(model, pool_ids, cand_embs, state_t)
                
                ndcgs.append(ndcg_at_k(slate, positives))
                ilds.append(ild(slate, movie_emb))
                hits.append(1.0 if any(m in positives for m in slate) else 0.0)
                genre_concs.append(per_slate_genre_conc(slate))
                all_recs.update(slate)
            
            coverage = len(all_recs) / len(movie_emb)
            recall_k = recall_hits / len(sampled_users)
            
            results[label] = {
                'ndcg': np.mean(ndcgs),
                'ndcg_se': stats.sem(ndcgs),
                'ild': np.mean(ilds),
                'hit_rate': np.mean(hits),
                'coverage': coverage,
                'unique_items': len(all_recs),
                'recall40': recall_k,
                'genre_conc': np.mean(genre_concs) * 100,
            }
    
    # Print results
    print("\n" + "=" * 90)
    print(f"  {'System':<30} {'NDCG@10':>10} {'ILD':>8} {'HitRate':>10} {'Coverage':>10} {'GenreConc':>10} {'Recall@40':>10}")
    print("=" * 90)
    for label, r in results.items():
        print(f"  {label:<30} {r['ndcg']:>10.4f} {r['ild']:>8.4f} {r['hit_rate']:>10.4f} {r['coverage']:>10.4f} {r['genre_conc']:>9.1f}% {r['recall40']:>10.1%}")
    print("=" * 90)
    
    # Direct comparison
    print("\n--- DECISION GATE ---")
    kronos_div = results["Kronos (diverse pool)"]
    mmr_div = results["MMR (diverse pool)"]
    print(f"  On diverse pool:")
    print(f"    NDCG:     Kronos={kronos_div['ndcg']:.4f}  MMR={mmr_div['ndcg']:.4f}  Δ={kronos_div['ndcg']-mmr_div['ndcg']:+.4f}")
    print(f"    ILD:      Kronos={kronos_div['ild']:.4f}  MMR={mmr_div['ild']:.4f}  Δ={kronos_div['ild']-mmr_div['ild']:+.4f}")
    print(f"    HitRate:  Kronos={kronos_div['hit_rate']:.4f}  MMR={mmr_div['hit_rate']:.4f}  Δ={kronos_div['hit_rate']-mmr_div['hit_rate']:+.4f}")
    print(f"    Coverage: Kronos={kronos_div['coverage']:.4f}  MMR={mmr_div['coverage']:.4f}  Ratio={kronos_div['coverage']/mmr_div['coverage']:.1f}×")
    print(f"    GenreConc: Kronos={kronos_div['genre_conc']:.1f}%  MMR={mmr_div['genre_conc']:.1f}%")
    
    if kronos_div['ndcg'] > mmr_div['ndcg']:
        print("\n  ✅ SIGNAL: Kronos handles diverse pool better on NDCG → retraining likely worthwhile")
    else:
        print("\n  ⚠️ SIGNAL: Kronos does NOT beat MMR on diverse pool NDCG → retraining may not help")
