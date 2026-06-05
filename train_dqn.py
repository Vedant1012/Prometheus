#!/usr/bin/env python3
"""
train_dqn.py — Slate-Based DQN Baseline for Kronos Comparison (FINAL)

Verified against actual project files:
  - _load_sbert_model_and_embeddings() returns 4 values
  - movie_embeddings values are CPU torch.Tensor — .numpy() works directly
  - UserState(user_id) is positional, not keyword
  - BC warm-start removed — SlateGenerator is LSTM, DQN is MLP
  - FIXED: timestamp parsed as raw float64 Unix seconds — no pd.to_datetime
    (avoids nanosecond overflow that caused loss explosion on ML-25M)

Usage:
    python train_dqn.py --dataset ml1m
    python train_dqn.py --dataset ml25m
"""

import os
import sys
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from tqdm import tqdm

sys.path.append(os.getcwd())

# ── ARGS ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset",       choices=["ml1m", "ml25m"], required=True)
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

# ── SEED ──────────────────────────────────────────────────────────────────────
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── CONFIG ────────────────────────────────────────────────────────────────────
STATE_SIZE     = 389
EMBEDDING_DIM  = 384
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
INPUT_DIM      = STATE_SIZE + EMBEDDING_DIM   # 773

if args.dataset == "ml1m":
    from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
    from src.utils.candidate_generators_ml1m import (
        get_precision_recommendations,
        get_discovery_recommendations,
        _load_sbert_model_and_embeddings as load_sbert_model_and_embeddings,
    )
    from train_composition_agent import state_to_vector
    ENV_CLASS = SlateRecSimEnvironmentML1M
    SAVE_DIR  = "artifacts/models_dqn_ml1m"
    LABEL     = "DQN ML-1M"
else:
    from src.environments.slate_env import SlateRecSimEnvironment, UserState
    from src.utils.candidate_generators import (
        get_precision_recommendations,
        get_discovery_recommendations,
        _load_sbert_model_and_embeddings as load_sbert_model_and_embeddings,
    )
    from train_composition_agent import state_to_vector
    ENV_CLASS = SlateRecSimEnvironment
    SAVE_DIR  = "artifacts/models_dqn_ml25m"
    LABEL     = "DQN ML-25M"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# DQN NETWORK
# ══════════════════════════════════════════════════════════════════════════════
class SlateQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1).view(B * N, INPUT_DIM)
        return self.net(x).view(B, N)


# ══════════════════════════════════════════════════════════════════════════════
# REPLAY BUFFER
# ══════════════════════════════════════════════════════════════════════════════
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(args)

    def sample(self, batch_size: int):
        return zip(*random.sample(self.buf, batch_size))

    def __len__(self):
        return len(self.buf)


# ══════════════════════════════════════════════════════════════════════════════
# CANDIDATE POOL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_candidate_pool(uid, env, sbert_map):
    """
    sbert_map values are CPU torch.Tensor — .numpy() is safe directly.
    """
    zero_vec  = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
    user_hist = user_data["movieId"].tolist()
    if not user_hist:
        return None, None, None

    bpr_all  = get_precision_recommendations(uid, n=120) or []
    sbert_c  = get_discovery_recommendations(user_hist[-5:], n=20) or []
    seen, raw_pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            raw_pool.append(mid)
        if len(raw_pool) == NUM_CANDIDATES:
            break
    while len(raw_pool) < NUM_CANDIDATES and raw_pool:
        raw_pool.append(raw_pool[0])
    if not raw_pool:
        return None, None, None

    cand_embs = np.array([
        sbert_map[mid].numpy() if mid in sbert_map else zero_vec
        for mid in raw_pool
    ])
    return user_hist, raw_pool, cand_embs


# ══════════════════════════════════════════════════════════════════════════════
# REWARD
# ══════════════════════════════════════════════════════════════════════════════
def compute_reward(slate_ids: list, positives: set) -> float:
    return 1.0 if any(mid in positives for mid in slate_ids) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# ACTION SELECTION
# ══════════════════════════════════════════════════════════════════════════════
def select_action(q_net, state_t, cand_t, epsilon):
    if random.random() < epsilon:
        return sorted(random.sample(range(NUM_CANDIDATES), SLATE_SIZE))
    with torch.no_grad():
        q_vals = q_net(state_t, cand_t)[0]
    return q_vals.topk(SLATE_SIZE).indices.cpu().tolist()


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN STEP
# ══════════════════════════════════════════════════════════════════════════════
def train_step(q_net, target_net, optimizer, buffer, batch_size):
    if len(buffer) < batch_size:
        return None

    (states, cand_embs, actions, rewards,
     next_states, next_cand_embs, dones) = buffer.sample(batch_size)

    states_t      = torch.FloatTensor(np.array(states)).to(DEVICE)
    cand_t        = torch.FloatTensor(np.array(cand_embs)).to(DEVICE)
    rewards_t     = torch.FloatTensor(rewards).to(DEVICE)
    next_states_t = torch.FloatTensor(np.array(next_states)).to(DEVICE)
    next_cand_t   = torch.FloatTensor(np.array(next_cand_embs)).to(DEVICE)
    dones_t       = torch.FloatTensor(dones).to(DEVICE)

    actions_t = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    q_all     = q_net(states_t, cand_t)
    q_current = torch.gather(q_all, 1, actions_t).mean(dim=1)

    with torch.no_grad():
        q_next     = target_net(next_states_t, next_cand_t)
        q_next_max = q_next.topk(SLATE_SIZE, dim=1).values.mean(dim=1)
        q_target   = rewards_t + args.gamma * q_next_max * (1.0 - dones_t)

    loss = nn.MSELoss()(q_current, q_target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print(f"\n--- {LABEL} TRAINING ---")
    print(f"Device: {DEVICE} | lr={args.lr} | γ={args.gamma} | "
          f"ε={args.epsilon}→{args.epsilon_min} | buffer={args.buffer_size}")

    env = ENV_CLASS()

    # 4-tuple: sbert_model, movie_embeddings, all_movie_ids, all_embeddings
    _, sbert_map, _, _ = load_sbert_model_and_embeddings()
    print(f"Env initialized | {len(env.valid_user_ids)} users")

    pos_df = env.test_df[env.test_df["rating"] >= 4.0]
    user_to_positives = (
        pos_df.groupby("userId")["movieId"]
        .apply(lambda x: set(x.tolist()))
        .to_dict()
    )

    q_net      = SlateQNetwork().to(DEVICE)
    target_net = SlateQNetwork().to(DEVICE)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    optimizer  = optim.Adam(q_net.parameters(), lr=args.lr)
    buffer     = ReplayBuffer(args.buffer_size)

    print("Training from scratch (no BC warm-start — LSTM/MLP mismatch)")

    epsilon    = args.epsilon
    step_count = 0
    rng        = np.random.default_rng(seed=args.seed)

    for episode in tqdm(range(1, args.episodes + 1), desc=LABEL):
        uid = int(rng.choice(env.valid_user_ids))

        user_hist, raw_pool, cand_embs = build_candidate_pool(uid, env, sbert_map)
        if user_hist is None:
            continue

        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")

        timestamps = (
            user_data["timestamp"].values.astype("datetime64[s]").astype(np.float64)
        )
        if len(timestamps) >= 2:
            time_since_last = float(timestamps[-1] - timestamps[-2]) / (86400 * 30)
        else:
            time_since_last = 0.0


        # UserState(user_id) — positional, verified from slate_env.py line 11
        so = UserState(uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.time_since_last    = time_since_last
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]
        sv = state_to_vector(so, env)

        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        cand_t  = torch.FloatTensor(cand_embs).unsqueeze(0).to(DEVICE)

        action_indices = select_action(q_net, state_t, cand_t, epsilon)
        slate_ids = [raw_pool[i] for i in action_indices if i < len(raw_pool)]
        reward    = compute_reward(slate_ids, user_to_positives.get(uid, set()))

        so_next = UserState(uid)
        so_next.rating_count       = so.rating_count
        so_next.avg_rating         = so.avg_rating
        so_next.session_length     = 1
        so_next.time_since_last    = time_since_last
        so_next.genre_diversity    = 0.0
        so_next.recent_history_ids = user_hist[-5:]
        sv_next = state_to_vector(so_next, env)

        buffer.push(sv, cand_embs, action_indices, reward,
                    sv_next, cand_embs, 1.0)

        loss = train_step(q_net, target_net, optimizer, buffer, args.batch_size)

        step_count += 1
        if step_count % args.target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)

        if episode % args.save_every == 0:
            loss_str = f"{loss:.4f}" if loss is not None else "n/a"
            tqdm.write(
                f"Episode {episode:5d} | Loss {loss_str} | "
                f"Reward {reward:.1f} | ε {epsilon:.3f} | Buffer {len(buffer):,}"
            )
            ckpt = os.path.join(SAVE_DIR, f"dqn_episode{episode}.pth")
            torch.save(q_net.state_dict(), ckpt)

    print(f"\n{LABEL} training complete. Checkpoints in {SAVE_DIR}/")


if __name__ == "__main__":
    main()
