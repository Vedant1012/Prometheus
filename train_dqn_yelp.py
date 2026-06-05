#!/usr/bin/env python3
"""
train_dqn_yelp.py â€” Optimized DQN Baseline for yelp CDs & Vinyl.
- BPR + SBERT + History Caching (0.1s - 0.2s / it)
- MLP-based Slate-Q Architecture
"""

import os, sys, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from tqdm import tqdm
import joblib

sys.path.append(os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment, UserState
from src.utils.candidate_generators_yelp import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
    _load_bpr_components
)
from train_composition_agent_yelp import state_to_vector

# â”€â”€ CONFIG â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
STATE_SIZE     = 389
EMBEDDING_DIM  = 384
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
INPUT_DIM      = STATE_SIZE + EMBEDDING_DIM  # 773
SAVE_DIR       = "artifacts/models_dqn_yelp"

parser = argparse.ArgumentParser()
parser.add_argument("--episodes",      type=int,   default=20000)
parser.add_argument("--lr",            type=float, default=0.0001)
parser.add_argument("--gamma",         type=float, default=0.98)
parser.add_argument("--epsilon",       type=float, default=1.0)
parser.add_argument("--epsilon-min",   type=float, default=0.05)
parser.add_argument("--epsilon-decay", type=float, default=0.9995)
parser.add_argument("--buffer-size",   type=int,   default=50000)
parser.add_argument("--batch-size",    type=int,   default=64)
parser.add_argument("--target-update", type=int,   default=500)
parser.add_argument("--save-every",    type=int,   default=1000)
parser.add_argument("--seed",          type=int,   default=42)
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# â”€â”€ NETWORK & BUFFER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class SlateQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, state, candidates):
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1).view(B * N, INPUT_DIM)
        return self.net(x).view(B, N)

class ReplayBuffer:
    def __init__(self, capacity): self.buf = deque(maxlen=capacity)
    def push(self, *args): self.buf.append(args)
    def sample(self, n): return zip(*random.sample(self.buf, n))
    def __len__(self): return len(self.buf)

# â”€â”€ OPTIMIZED POOL BUILDER â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
    cand_embs = np.array([sbert_map.get(mid, zero_vec) for mid in raw_pool])
    return raw_pool, cand_embs

# â”€â”€ MAIN â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    env = YelpSlateRecSimEnvironment()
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
        else: BPR_CACHE[_uid] = []

    SBERT_CACHE = {uid: get_discovery_recommendations(HISTORY_CACHE[uid][-5:], n=20) for uid in tqdm(user_ids, desc="SBERT")}
    
    AVG_RATING_CACHE = env.train_df.groupby('userId')['rating'].mean().to_dict()
    print(f"Avg rating cache ready: {len(AVG_RATING_CACHE):,} users.")
    
    q_net, t_net = SlateQNetwork().to(DEVICE), SlateQNetwork().to(DEVICE)
    t_net.load_state_dict(q_net.state_dict())
    optimizer, buffer = optim.Adam(q_net.parameters(), lr=args.lr), ReplayBuffer(args.buffer_size)
    
    pos_map = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["itemId"].apply(set).to_dict()
    epsilon, step_count = args.epsilon, 0

    for episode in tqdm(range(1, args.episodes + 1), desc="DQN yelp"):
        uid = np.random.choice(env.valid_user_ids)
        u_hist = HISTORY_CACHE.get(uid, [])
        if not u_hist: continue
        
        raw_pool, cand_embs = build_candidate_pool(uid, u_hist, item_id_to_idx, sbert_map, BPR_CACHE, SBERT_CACHE)
        
        so = UserState(uid); so.rating_count = len(u_hist); so.avg_rating = float(AVG_RATING_CACHE.get(uid, 3.5))
        so.session_length = 0; so.recent_history_ids = u_hist[-5:]; sv = state_to_vector(so, env)
        
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        cand_t = torch.FloatTensor(cand_embs).unsqueeze(0).to(DEVICE)
        
        if random.random() < epsilon: action_indices = sorted(random.sample(range(NUM_CANDIDATES), SLATE_SIZE))
        else: action_indices = q_net(state_t, cand_t)[0].topk(SLATE_SIZE).indices.tolist()
        
        slate_ids = [raw_pool[i] for i in action_indices]
        reward = 1.0 if any(mid in pos_map.get(uid, set()) for mid in slate_ids) else 0.0
        
        buffer.push(sv, cand_embs, action_indices, reward, sv, cand_embs, 1.0)
        
        if len(buffer) >= args.batch_size:
            b_s, b_c, b_a, b_r, b_ns, b_nc, b_d = buffer.sample(args.batch_size)
            curr_q = torch.gather(q_net(torch.FloatTensor(np.array(b_s)).to(DEVICE), torch.FloatTensor(np.array(b_c)).to(DEVICE)), 1, torch.tensor(b_a, device=DEVICE)).mean(1)
            with torch.no_grad():
                next_q = t_net(torch.FloatTensor(np.array(b_ns)).to(DEVICE), torch.FloatTensor(np.array(b_nc)).to(DEVICE)).topk(SLATE_SIZE, 1).values.mean(1)
                target = torch.FloatTensor(b_r).to(DEVICE) + args.gamma * next_q * (1.0 - torch.FloatTensor(b_d).to(DEVICE))
            loss = nn.MSELoss()(curr_q, target)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q_net.parameters(), 1.0); optimizer.step()
        
        step_count += 1
        if step_count % args.target_update == 0: t_net.load_state_dict(q_net.state_dict())
        epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)

        if episode % args.save_every == 0:
            torch.save(q_net.state_dict(), os.path.join(SAVE_DIR, f"dqn_episode{episode}.pth"))

if __name__ == "__main__": main()

