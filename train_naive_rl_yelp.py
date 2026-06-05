#!/usr/bin/env python3
"""
train_naive_rl_yelp.py â€” Naive RL Baseline for yelp CDs & Vinyl.
- Reward = Env Reward (Hit/Miss) - 0.5 * Intra-Slate Diversity Penalty
- BPR + SBERT + History Caching (0.1s - 0.2s / it)
"""

import os, sys, random
import numpy as np
from tqdm import tqdm
import torch
import torch.optim as optim
import joblib

sys.path.append(os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators_yelp import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
    _load_bpr_components
)
from train_composition_agent_yelp import state_to_vector

# â”€â”€ CONFIG â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
NUM_EPISODES     = 20000
SAVE_EVERY       = 1000
LEARNING_RATE    = 1e-4
STATE_SIZE       = 389
EMBEDDING_DIM    = 384
HIDDEN_DIM       = 256
SLATE_SIZE       = 10
NUM_CANDIDATES   = 40
DIVERSITY_LAMBDA = 0.5
SAVE_DIR         = "artifacts/models_naive_rl_yelp"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_candidate_pool(uid, user_hist, item_id_to_idx, sbert_map, bpr_cache, sbert_cache):
    bpr_all = bpr_cache.get(uid, [])
    sbert_c = sbert_cache.get(uid, [])
    seen, raw_pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:40]:
        if mid not in seen:
            seen.add(mid)
            raw_pool.append(mid)
        if len(raw_pool) == NUM_CANDIDATES: break
    while len(raw_pool) < NUM_CANDIDATES and raw_pool: raw_pool.append(raw_pool[0])
    
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    cand_embs = torch.FloatTensor(np.array([sbert_map.get(mid, zero_vec) for mid in raw_pool])).unsqueeze(0).to(DEVICE)
    return raw_pool, cand_embs

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    env = YelpSlateRecSimEnvironment()
    pos_map = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["itemId"].apply(set).to_dict()
    
    _, sbert_map_raw, _, _ = _load_sbert_model_and_embeddings()
    item_id_to_idx = {asin: i for i, asin in enumerate(sbert_map_raw.keys())}
    sbert_map = {mid: (v.numpy() if hasattr(v, 'numpy') else v) for mid, v in sbert_map_raw.items()}

    # --- CACHING ---
    print("Pre-caching BPR + SBERT + History...")
    user_ids = env.train_df['userId'].unique()
    HISTORY_CACHE = env.train_df.groupby('userId')['itemId'].apply(list).to_dict()
    _bpr_model, _bpr_dataset = _load_bpr_components()
    _u_map, _, _i_map, _ = _bpr_dataset.mapping()
    _rev_i = {v: k for k, v in _i_map.items()}
    _all_i = list(_i_map.values())   # built ONCE
    BPR_CACHE = {}
    for _uid in tqdm(user_ids, desc="BPR"):
        if _uid in _u_map:
            _scores = _bpr_model.predict(_u_map[_uid], _all_i)
            BPR_CACHE[_uid] = [_rev_i[i] for i in np.argsort(-_scores)[:120]]
        else:
            BPR_CACHE[_uid] = []

    SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE[uid][-5:], n=20) for uid in tqdm(user_ids, desc="SBERT")}
    AVG_RATING_CACHE = env.train_df.groupby('userId')['rating'].mean().to_dict()

    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    optimizer = optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    
    baseline = 0.0

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc="Naive RL yelp"):
        uid = np.random.choice(env.valid_user_ids)
        u_hist = HISTORY_CACHE.get(uid, [])
        if not u_hist: continue
        
        raw_pool, cand_embs = build_candidate_pool(uid, u_hist, item_id_to_idx, sbert_map, BPR_CACHE, SBERT_CACHE)
        
        so = UserState(uid); so.rating_count = len(u_hist); so.avg_rating = float(AVG_RATING_CACHE.get(uid, 3.5))
        so.session_length = 0; so.recent_history_ids = u_hist[-5:]
        sv = state_to_vector(so, env); u_state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        
        indices, log_probs = generator.choose_actions(u_state_t, cand_embs)
        
        slate_ids = [raw_pool[idx.item()] for idx in indices[0]]
        env_reward = 1.0 if any(mid in pos_map.get(uid, set()) for mid in slate_ids) else 0.0
        
        # Calculate Diversity Penalty
        slate_embs = cand_embs[0, indices[0]]
        avg_emb = torch.mean(slate_embs, dim=0, keepdim=True)
        cos_sim = torch.nn.functional.cosine_similarity(slate_embs, avg_emb).mean()
        div_penalty = DIVERSITY_LAMBDA * cos_sim
        
        final_reward = env_reward - div_penalty
        baseline = 0.99 * baseline + 0.01 * final_reward.item()
        
        loss = -torch.mean(log_probs * (final_reward - baseline))
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        if episode % SAVE_EVERY == 0:
            torch.save(generator.state_dict(), os.path.join(SAVE_DIR, f"naive_rl_episode{episode}.pth"))

if __name__ == "__main__": main()

