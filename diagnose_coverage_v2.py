#!/usr/bin/env python3
"""
diagnose_coverage_v2.py — Check whether the template collapse is:
  (a) A model-level issue (peaked softmax → same argmax for different pools)
  (b) A candidate-pool issue (BPR/SBERT returning same items for every user)
  (c) A training issue (model genuinely didn't learn user-dependent behavior)
  
Test: Run λ=0.10 model with deterministic=False (stochastic sampling).
If coverage recovers, the model learned a peaked but not degenerate distribution.
If coverage stays collapsed, the model genuinely has a single mode.
"""
import os, sys, joblib
import numpy as np
import torch
from tqdm import tqdm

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

def build_pool(uid, user_hist, movie_emb):
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen: seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    def _get_emb(mid):
        v = movie_emb.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    return pool, torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))

def eval_model(label, ckpt_path, env, movie_emb, deterministic, n_episodes=500):
    model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()

    all_recs = set()
    all_slates = []
    all_pools = []
    rng = np.random.default_rng(seed=42)

    for _ in tqdm(range(n_episodes), desc=f"{label} (det={deterministic})"):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist: continue

        pool_ids, cand_embs = build_pool(uid, user_hist, movie_emb)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)
        all_pools.append(tuple(pool_ids))

        so = UserState(uid)
        so.rating_count = len(user_hist)
        so.avg_rating = float(user_data["rating"].mean())
        so.session_length = 0
        so.time_since_last = 0.0
        so.genre_diversity = 0.0
        so.recent_history_ids = user_hist[-5:]
        state_t = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=deterministic)
            slate = tuple(pool_ids[i] for i in action_indices[0].tolist())

        all_recs.update(slate)
        all_slates.append(slate)

    unique_pools = len(set(all_pools))
    unique_slates = len(set(all_slates))
    unique_items = len(all_recs)

    print(f"\n  {label} (deterministic={deterministic}):")
    print(f"    Unique candidate pools: {unique_pools} / {n_episodes}")
    print(f"    Unique slates:          {unique_slates} / {n_episodes}")
    print(f"    Unique items:           {unique_items}")
    print(f"    Coverage:               {unique_items / len(movie_emb):.4f}")

if __name__ == "__main__":
    print("Loading environment...")
    env = SlateRecSimEnvironment()
    movie_emb = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                 for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}

    # Test 1: λ=0.10 deterministic vs stochastic
    ckpt_010 = "artifacts/models_act3_kronos_ml25m_lambda010/generator_kronos_episode_20000.pth"
    eval_model("λ=0.10", ckpt_010, env, movie_emb, deterministic=True)
    eval_model("λ=0.10", ckpt_010, env, movie_emb, deterministic=False)

    # Test 2: λ=0.75 deterministic vs stochastic
    ckpt_075 = "artifacts/models_act3_kronos_ml25m_lambda075/generator_kronos_episode_20000.pth"
    eval_model("λ=0.75", ckpt_075, env, movie_emb, deterministic=True)
    eval_model("λ=0.75", ckpt_075, env, movie_emb, deterministic=False)

    # Control: λ=0.50 (Kronos Full) — should be healthy either way
    ckpt_050 = "artifacts/models_act3_kronos_ml25m_lambda050/generator_kronos_episode_20000.pth"
    eval_model("λ=0.50", ckpt_050, env, movie_emb, deterministic=True)
    eval_model("λ=0.50", ckpt_050, env, movie_emb, deterministic=False)
