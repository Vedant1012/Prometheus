#!/usr/bin/env python3
"""
train_naive_reward_shaping_ml1m.py
Naive Reward Shaping baseline: R_env + λ·ILD — MovieLens-1M
Ported from train_naive_reward_shaping.py (25M version).
"""

import os, sys
import numpy as np
from tqdm import tqdm

import torch
import torch.optim as optim
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M  # ← ML-1M
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from src.utils.candidate_generators_ml1m import (                        # ← ML-1M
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
NUM_CANDIDATES          = 40

MODEL_SAVE_DIR            = 'artifacts/models_naive_shaping_ml1m'          # ← ML-1M
PRETRAINED_GENERATOR_PATH = 'artifacts/models_act2/bc_baseline_agent_ml1m.pth'  # ← ML-1M
ML1M_EMBEDDINGS_PATH      = 'artifacts/ml1m_movie_embeddings.pkl'          # ← ML-1M

DIVERSITY_LAMBDA = 0.5
GRAD_CLIP_NORM   = 1.0


# ══════════════════════════════════════════════════════════════════════════════
# UTILS  (unchanged from 25M)
# ══════════════════════════════════════════════════════════════════════════════
def compute_slate_ild(slate_embs: torch.Tensor) -> torch.Tensor:
    normed   = F.normalize(slate_embs, p=2, dim=1)
    sim      = normed @ normed.T
    K        = slate_embs.size(0)
    mask     = ~torch.eye(K, dtype=torch.bool, device=slate_embs.device)
    mean_sim = sim[mask].mean()
    return 1.0 - mean_sim


def compute_env_reward(env, user_id, slate_movie_ids) -> float:
    user_test    = env.test_df[
        (env.test_df['userId'] == user_id) &
        (env.test_df['rating'] >= 4.0)
    ]
    future_liked = set(user_test['movieId'].unique())
    return float(len(future_liked.intersection(set(slate_movie_ids))))


def build_candidate_pool(user_id, user_history_ids, movie_embeddings, device):
    bpr_all     = get_precision_recommendations(user_id, n=120) or []
    bpr_primary = bpr_all[:20]
    bpr_padding = bpr_all[20:]
    sbert_cands = get_discovery_recommendations(user_history_ids[-5:], n=20) or []

    seen, pool = set(), []
    for mid in bpr_primary + sbert_cands + bpr_padding:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break

    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(pool[0])

    if len(pool) == 0:
        pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(
        np.stack([movie_embeddings.get(mid, zero_vec) for mid in pool])
    ).unsqueeze(0).to(device)

    return pool, embs


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    device = torch.device(
        'cuda' if torch.cuda.is_available()  else
        'mps'  if torch.backends.mps.is_available() else
        'cpu'
    )
    print(f'--- Naive Reward-Shaping RL (ML-1M) TRAINING INITIATED ---')  # ← ML-1M
    print(f'Device          : {device}')
    print(f'Diversity λ     : {DIVERSITY_LAMBDA}')
    print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

    env = SlateRecSimEnvironmentML1M()                                     # ← ML-1M

    # Discriminator frozen — used only for movie_embeddings lookup
    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA,
        embedding_path=ML1M_EMBEDDINGS_PATH                                # ← ML-1M
    ).to(device)
    discriminator.eval()
    for param in discriminator.parameters():
        param.requires_grad = False

    generator = SlateGenerator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
    ).to(device)

    if os.path.exists(PRETRAINED_GENERATOR_PATH):
        generator.load_state_dict(
            torch.load(PRETRAINED_GENERATOR_PATH, map_location=device, weights_only=True)
        )
        print(f'✅ BC warm start loaded from {PRETRAINED_GENERATOR_PATH}')
    else:
        print(f'⚠️  BC weights not found — training from scratch.')

    gen_optimizer     = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)
    reward_baseline   = 0.0
    baseline_momentum = 0.99

    print('Starting Naive Reward-Shaping training loop...')

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Naive RL Episodes'):
        gen_optimizer.zero_grad()

        state_obj        = env.reset()
        user_id          = state_obj.user_id
        user_state_vec   = state_to_vector(state_obj, env)
        user_history_ids = env.train_df[
            env.train_df['userId'] == user_id
        ]['movieId'].tolist()

        pool_ids, cand_embs = build_candidate_pool(
            user_id, user_history_ids,
            discriminator.movie_embeddings, device
        )

        user_state_tensor         = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
        action_indices, log_probs = generator.choose_actions(
            user_state_tensor, cand_embs, deterministic=False
        )

        action_indices_np = action_indices[0].cpu().numpy().tolist()
        slate_movie_ids   = [pool_ids[idx] for idx in action_indices_np]
        slate_embs        = cand_embs[0, action_indices[0], :]  # (10, 384)

        R_env   = compute_env_reward(env, user_id, slate_movie_ids)
        R_div   = compute_slate_ild(slate_embs).item()
        R_total = R_env + DIVERSITY_LAMBDA * R_div

        # Note: baseline updates before advantage — matches 25M version intentionally
        reward_baseline = (
            baseline_momentum * reward_baseline
            + (1.0 - baseline_momentum) * R_total
        )
        advantage = R_total - reward_baseline

        log_prob_sum = log_probs.sum(dim=1)
        loss         = -(log_prob_sum * advantage).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), GRAD_CLIP_NORM)
        gen_optimizer.step()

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

    print('Naive Reward-Shaping ML-1M training complete.')
