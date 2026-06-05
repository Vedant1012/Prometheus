# import os
# import numpy as np
# from tqdm import tqdm

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torch.nn.functional as F

# # --- Import your custom modules ---
# from src.environments.slate_env import SlateRecSimEnvironment, UserState
# from src.imitation_learning.generator import SlateGenerator
# from src.imitation_learning.airl_discriminator import AIRLDiscriminator
# from src.utils.candidate_generators import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
# )
# from train_composition_agent import state_to_vector


# # ==========================
# # 1. CONFIGURATION
# # ==========================
# NUM_EPISODES = 20000          # Match Kronos training
# SAVE_EVERY = 1000
# GEN_LEARNING_RATE = 1e-4
# GAMMA = 0.99                  # For consistency with AIRL

# STATE_SIZE = 389
# EMBEDDING_DIM = 384
# HIDDEN_DIM = 256
# SLATE_SIZE = 10
# NUM_CANDIDATES_PER_TOOL = 20
# NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

# MODEL_SAVE_DIR = "artifacts/models_naive_shaping"
# PRETRAINED_GENERATOR_PATH = "artifacts/models_act2/bc_baseline_agent.pth"

# # Diversity weight for R_env + lambda * R_div
# DIVERSITY_LAMBDA = 0.5


# # ==========================
# # 2. UTILS
# # ==========================
# def compute_slate_ild(slate_embs: torch.Tensor) -> torch.Tensor:
#     """
#     ILD for a slate: 1 - mean pairwise cosine similarity (matching Equation (1)). [file:43]
#     slate_embs: [K, d] tensor for K = SLATE_SIZE items.
#     Returns a scalar tensor.
#     """
#     # Normalize embeddings
#     normed = F.normalize(slate_embs, p=2, dim=1)  # [K, d]
#     # Cosine similarity matrix
#     sim = normed @ normed.T                       # [K, K]

#     K = slate_embs.size(0)
#     # Exclude diagonal
#     mask = ~torch.eye(K, dtype=torch.bool, device=slate_embs.device)
#     mean_sim = sim[mask].mean()

#     ild = 1.0 - mean_sim
#     return ild


# def compute_env_reward(env: SlateRecSimEnvironment,
#                        user_id: int,
#                        slate_movie_ids) -> float:
#     """
#     Environment hit reward: number of items in the slate that the user
#     rates >= 4 in the held-out test set, as in the paper's MDP description. [file:43]
#     """
#     user_test = env.test_df[
#         (env.test_df["userId"] == user_id) &
#         (env.test_df["rating"] >= 4)
#     ]
#     future_liked = set(user_test["movieId"].unique())
#     return float(len(future_liked.intersection(set(slate_movie_ids))))


# # ==========================
# # 3. MAIN TRAINING LOOP
# # ==========================
# if __name__ == "__main__":
#     os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

#     # Device
#     device = torch.device(
#         "cuda" if torch.cuda.is_available()
#         else "mps" if torch.backends.mps.is_available()
#         else "cpu"
#     )
#     print(f"--- Naive Reward-Shaping RL TRAINING INITIATED ---")
#     print(f"Device: {device}")
#     print(f"Diversity Lambda (for R_env + λ*R_div): {DIVERSITY_LAMBDA}")

#     # Environment (loads train_df, test_df, candidate pipeline). [file:43]
#     env = SlateRecSimEnvironment()

#     # Discriminator only for frozen SBERT embeddings (no training).
#     discriminator = AIRLDiscriminator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
#     ).to(device)
#     discriminator.eval()

#     # Generator: same architecture as Kronos / BC. [file:43]
#     generator = SlateGenerator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#     ).to(device)

#     # Load BC warm-start
#     if os.path.exists(PRETRAINED_GENERATOR_PATH):
#         generator.load_state_dict(
#             torch.load(PRETRAINED_GENERATOR_PATH, map_location=device)
#         )
#         print(f"✅ Loaded pre-trained BC weights from {PRETRAINED_GENERATOR_PATH}")
#     else:
#         print(f"⚠️ BC weights not found at {PRETRAINED_GENERATOR_PATH}. Training from scratch.")

#     gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)

#     print("Starting Naive Reward-Shaping Training Loop...")

#     for episode in tqdm(range(1, NUM_EPISODES + 1), desc="Naive RL Episodes"):
#         gen_optimizer.zero_grad()

#         # ---- Sample user / initial state ----
#         state_obj: UserState = env.reset()
#         user_id = state_obj.user_id
#         user_state_vec = state_to_vector(state_obj, env)  # [389]

#         # Build candidate pool (same pipeline as Kronos). [file:43]
#         user_history_ids = env.train_df[
#             env.train_df["userId"] == user_id
#         ]["movieId"].tolist()

#         prec_candidates = get_precision_recommendations(
#             user_id, n=NUM_CANDIDATES_PER_TOOL
#         )
#         disc_candidates = get_discovery_recommendations(
#             user_history_ids, n=NUM_CANDIDATES_PER_TOOL
#         )
#         candidate_pool_ids = prec_candidates + disc_candidates

#         if len(candidate_pool_ids) < NUM_CANDIDATES:
#             candidate_pool_ids.extend(
#                 prec_candidates[: NUM_CANDIDATES - len(candidate_pool_ids)]
#             )

#         # --- Candidate embeddings from discriminator.movie_embeddings ---
#         candidate_embs_np = [
#             discriminator.movie_embeddings.get(
#                 mid, discriminator.movie_embeddings[0]
#             )
#             for mid in candidate_pool_ids
#         ]
#         candidate_embs = torch.from_numpy(
#             np.stack(candidate_embs_np, axis=0)
#         ).unsqueeze(0).to(device)  # [1, 40, 384]

#         # --- Generator chooses slate (stochastic policy) ---
#         user_state_tensor = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
#         action_indices, log_probs = generator.choose_actions(
#             user_state_tensor, candidate_embs
#         )
#         # action_indices: [1, K], log_probs: [1, K]

#         # Convert indices to movie IDs and embeddings
#         action_indices_np = action_indices[0].cpu().numpy().tolist()
#         slate_movie_ids = [candidate_pool_ids[idx] for idx in action_indices_np]

#         slate_embs = candidate_embs[0, action_indices[0], :]  # [K, 384]

#         # --- Compute environment reward (hits in test_df) ---
#         R_env = compute_env_reward(env, user_id, slate_movie_ids)

#         # --- Compute diversity reward (ILD) ---
#         R_div = compute_slate_ild(slate_embs).item()

#         # --- Total reward ---
#         R_total = R_env + DIVERSITY_LAMBDA * R_div

#         # --- REINFORCE loss ---
#         log_prob_sum = log_probs.sum(dim=1)         # [1]
#         loss = - (log_prob_sum * R_total).mean()    # scalar

#         loss.backward()
#         gen_optimizer.step()

#         if episode % SAVE_EVERY == 0:
#             print(
#                 f"\nEpisode {episode}: "
#                 f"Loss: {loss.item():.4f}, "
#                 f"R_env: {R_env:.3f}, R_div: {R_div:.3f}, R_total: {R_total:.3f}"
#             )
#             ckpt_path = os.path.join(
#                 MODEL_SAVE_DIR, f"generator_naive_shaping_episode_{episode}.pth"
#             )
#             torch.save(generator.state_dict(), ckpt_path)
#             print(f"✅ Saved checkpoint to {ckpt_path}")


#!/usr/bin/env python3
"""
train_naive_reward_shaping.py
Naive Reward Shaping baseline: R_env + λ·ILD — MovieLens-25M

Bugs fixed vs original:
  1. BC warm start path corrected (_25m suffix)
  2. REINFORCE baseline (running mean, momentum=0.99)
  3. Candidate pool deduplication — mirrors eval pool construction exactly
  4. Cold-start guard in build_candidate_pool
  5. weights_only=True in torch.load — PyTorch 2.6 compatible
  6. clip_grad_norm_(max_norm=1.0) — matches train_kronos.py
  7. tqdm.write for checkpoint confirmation — no progress bar interference
  8. deterministic=False during training
"""

import os, sys
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
)
from train_composition_agent import state_to_vector

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
NUM_EPISODES            = 20000
SAVE_EVERY              = 1000
GEN_LEARNING_RATE       = 1e-4
GAMMA                   = 0.99

STATE_SIZE              = 389
EMBEDDING_DIM           = 384
HIDDEN_DIM              = 256
SLATE_SIZE              = 10
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES          = NUM_CANDIDATES_PER_TOOL * 2   # 40

MODEL_SAVE_DIR            = 'artifacts/models_naive_shaping'
PRETRAINED_GENERATOR_PATH = 'artifacts/models_act2/bc_baseline_agent_25m.pth'  # ← FIXED

DIVERSITY_LAMBDA = 0.5
GRAD_CLIP_NORM   = 1.0


# ══════════════════════════════════════════════════════════════════════════════
# UTILS
# ══════════════════════════════════════════════════════════════════════════════
def compute_slate_ild(slate_embs: torch.Tensor) -> torch.Tensor:
    """
    ILD = 1 - mean pairwise cosine similarity over the slate.
    slate_embs: (K, embedding_dim)
    Returns scalar tensor.
    """
    normed   = F.normalize(slate_embs, p=2, dim=1)
    sim      = normed @ normed.T
    K        = slate_embs.size(0)
    mask     = ~torch.eye(K, dtype=torch.bool, device=slate_embs.device)
    mean_sim = sim[mask].mean()
    return 1.0 - mean_sim


def compute_env_reward(env, user_id, slate_movie_ids) -> float:
    """
    Hit reward: number of slate items the user rates >= 4 in held-out test set.
    """
    user_test    = env.test_df[
        (env.test_df['userId'] == user_id) &
        (env.test_df['rating'] >= 4.0)
    ]
    future_liked = set(user_test['movieId'].unique())
    return float(len(future_liked.intersection(set(slate_movie_ids))))


def build_candidate_pool(user_id, user_history_ids, movie_embeddings, device):
    """
    Deduped 40-item pool in natural BPR+SBERT order.
    Mirrors eval pool construction exactly.
    Falls back to random embedding-dict movies on cold-start users.
    """
    bpr_all     = get_precision_recommendations(user_id, n=120) or []
    bpr_primary = bpr_all[:20]
    bpr_padding = bpr_all[20:]
    sbert_cands = get_discovery_recommendations(
        user_history_ids[-5:], n=20
    ) or []

    seen, pool = set(), []
    for mid in bpr_primary + sbert_cands + bpr_padding:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break

    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(pool[0])

    # Cold-start guard — both BPR and SBERT returned empty
    if len(pool) == 0:
        pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(
        np.stack([movie_embeddings.get(mid, zero_vec) for mid in pool])
    ).unsqueeze(0).to(device)   # (1, 40, 384)

    return pool, embs


# ══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    device = torch.device(
        'cuda' if torch.cuda.is_available()  else
        'mps'  if torch.backends.mps.is_available() else
        'cpu'
    )
    print(f'--- Naive Reward-Shaping RL TRAINING INITIATED ---')
    print(f'Device          : {device}')
    print(f'Diversity λ     : {DIVERSITY_LAMBDA}')
    print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

    env = SlateRecSimEnvironment()

    # Discriminator used ONLY for frozen SBERT embeddings — not trained
    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
    ).to(device)
    discriminator.eval()
    for param in discriminator.parameters():
        param.requires_grad = False

    # Generator
    generator = SlateGenerator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
    ).to(device)

    if os.path.exists(PRETRAINED_GENERATOR_PATH):
        generator.load_state_dict(
            torch.load(
                PRETRAINED_GENERATOR_PATH,
                map_location=device,
                weights_only=True,      # PyTorch 2.6 compatible
            )
        )
        print(f'✅ BC warm start loaded from {PRETRAINED_GENERATOR_PATH}')
    else:
        print(f'⚠️  BC weights not found — training from scratch.')

    gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)

    # REINFORCE running baseline — reduces gradient variance
    # Note: generator trains on single-trajectory REINFORCE per episode.
    # Gradient variance is higher than Kronos (sparse R_env, no discriminator
    # smoothing). Baseline + grad clipping together stabilize early training.
    reward_baseline   = 0.0
    baseline_momentum = 0.99

    print('Starting Naive Reward-Shaping training loop...')

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Naive RL Episodes'):
        gen_optimizer.zero_grad()

        # ── Sample user ───────────────────────────────────────────────────
        state_obj        = env.reset()
        user_id          = state_obj.user_id
        user_state_vec   = state_to_vector(state_obj, env)
        user_history_ids = env.train_df[
            env.train_df['userId'] == user_id
        ]['movieId'].tolist()

        # ── Candidate pool ────────────────────────────────────────────────
        pool_ids, cand_embs = build_candidate_pool(
            user_id, user_history_ids,
            discriminator.movie_embeddings, device
        )

        # ── Generator chooses slate (stochastic during training) ──────────
        user_state_tensor         = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
        action_indices, log_probs = generator.choose_actions(
            user_state_tensor, cand_embs, deterministic=False
        )
        # action_indices: (1, 10)   log_probs: (1, 10)

        # ── Convert indices → movie IDs and embeddings ────────────────────
        action_indices_np = action_indices[0].cpu().numpy().tolist()
        slate_movie_ids   = [pool_ids[idx] for idx in action_indices_np]
        slate_embs        = cand_embs[0, action_indices[0], :]  # (10, 384)

        # ── Rewards ───────────────────────────────────────────────────────
        R_env   = compute_env_reward(env, user_id, slate_movie_ids)
        R_div   = compute_slate_ild(slate_embs).item()
        R_total = R_env + DIVERSITY_LAMBDA * R_div

        # ── REINFORCE with running baseline ───────────────────────────────
        reward_baseline = (
            baseline_momentum * reward_baseline
            + (1.0 - baseline_momentum) * R_total
        )
        advantage = R_total - reward_baseline

        log_prob_sum = log_probs.sum(dim=1)             # (1,)
        loss         = -(log_prob_sum * advantage).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), GRAD_CLIP_NORM)
        gen_optimizer.step()

        # ── Checkpoint ────────────────────────────────────────────────────
        if episode % SAVE_EVERY == 0:
            tqdm.write(
                f'Episode {episode:>6} | '
                f'Loss: {loss.item():.4f} | '
                f'R_env: {R_env:.3f} | '
                f'R_div: {R_div:.3f} | '
                f'R_total: {R_total:.3f} | '
                f'Baseline: {reward_baseline:.4f}'
            )
            ckpt_path = os.path.join(
                MODEL_SAVE_DIR,
                f'generator_naive_shaping_episode_{episode}.pth'
            )
            torch.save(generator.state_dict(), ckpt_path)
            tqdm.write(f'  ✓ Saved → {ckpt_path}')
