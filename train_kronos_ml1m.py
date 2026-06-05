# # train_kronos_ml1m.py

# import torch
# import torch.optim as optim
# import torch.nn as nn
# from torch.utils.data import DataLoader, Dataset

# import pandas as pd
# import numpy as np
# import os
# from tqdm import tqdm

# # --- Import our custom modules ---

# from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
# from src.imitation_learning.generator import SlateGenerator
# from src.imitation_learning.airl_discriminator import AIRLDiscriminator
# from src.utils.candidate_generators_ml1m import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
# )
# from train_composition_agent import state_to_vector

# # --- 1. CONFIGURATION ---

# NUM_EPISODES = 20000  # Total training episodes
# SAVE_EVERY = 1000     # Save checkpoint frequency

# GEN_LEARNING_RATE = 1e-4
# DISC_LEARNING_RATE = 1e-5
# BATCH_SIZE = 64
# GAMMA = 0.99

# # Architecture & Data
# STATE_SIZE = 389
# EMBEDDING_DIM = 384
# HIDDEN_DIM = 256
# SLATE_SIZE = 10
# NUM_CANDIDATES_PER_TOOL = 20
# NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

# # Paths (ML-1M)
# MODEL_SAVE_DIR = "artifacts/models_act3_kronos_ml1m"
# EXPERT_SLATES_PATH = "artifacts/expert_slates_ml1m.csv"
# PRETRAINED_GENERATOR_PATH = "artifacts/models_act2/bc_baseline_agent_ml1m.pth"

# # --- KDD INNOVATION: DIVERSITY REGULARIZATION ---
# # 0.0 = Standard AIRL (The "Trap")
# # 0.5 = Strong Diversity (The "Fix")
# DIVERSITY_LAMBDA = 0.5


# # --- 2. UPGRADED DATA LOADING ---

# class ExpertContextualDataset(Dataset):
#     """Creates (state, action, context) transitions from real expert histories."""

#     def __init__(self, train_df, expert_user_ids, env, movie_embeddings):
#         self.transitions = []
#         print("Processing expert histories into contextual (s, a, c) transitions...")

#         for user_id in tqdm(expert_user_ids, desc="Processing Expert Histories"):
#             history = train_df[train_df["userId"] == user_id].sort_values(
#                 by="timestamp"
#             )
#             if len(history) < 2:
#                 continue

#             history_embs = []
#             state_obj = UserState(user_id=user_id)

#             for i in range(1, len(history)):
#                 prev_movie_id = history.iloc[i - 1]["movieId"]
#                 if prev_movie_id in movie_embeddings:
#                     history_embs.append(movie_embeddings[prev_movie_id])

#                 # Context = mean embedding of history so far
#                 if not history_embs:
#                     slate_context = np.zeros(EMBEDDING_DIM)
#                 else:
#                     slate_context = np.mean(history_embs, axis=0)

#                 prev_history = history.iloc[:i]
#                 state_obj.rating_count = len(prev_history)
#                 state_obj.avg_rating = prev_history["rating"].mean()
#                 state_obj.recent_history_ids = prev_history.tail(5)[
#                     "movieId"
#                 ].tolist()
#                 state_vec = state_to_vector(state_obj, env)

#                 action = history.iloc[i]["movieId"]
#                 self.transitions.append((state_vec, action, slate_context))

#     def __len__(self):
#         return len(self.transitions)

#     def __getitem__(self, idx):
#         s, a, c = self.transitions[idx]
#         return (
#             torch.FloatTensor(s),
#             torch.tensor(a, dtype=torch.long),
#             torch.FloatTensor(c),
#         )


# # --- 3. MAIN TRAINING SCRIPT ---

# if __name__ == "__main__":
#     if not os.path.exists(MODEL_SAVE_DIR):
#         os.makedirs(MODEL_SAVE_DIR)

#     device = torch.device(
#         "cuda"
#         if torch.cuda.is_available()
#         else "mps"
#         if torch.backends.mps.is_available()
#         else "cpu"
#     )

#     print(f"--- KRONOS (ML-1M) TRAINING INITIATED ---")
#     print(f"Device: {device}")
#     print(f"Diversity Lambda: {DIVERSITY_LAMBDA}")

#     env = SlateRecSimEnvironmentML1M()
#     discriminator = AIRLDiscriminator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
#     ).to(device)

#     # Load expert user IDs from ML-1M expert slates
#     slates_df = pd.read_csv(EXPERT_SLATES_PATH)
#     expert_user_ids = slates_df["userId"].unique()
#     expert_dataset = ExpertContextualDataset(
#         env.train_df, expert_user_ids, env, discriminator.movie_embeddings
#     )
#     expert_dataloader = DataLoader(
#         expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
#     )

#     # Initialize Generator
#     generator = SlateGenerator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#     ).to(device)

#     if os.path.exists(PRETRAINED_GENERATOR_PATH):
#         generator.load_state_dict(
#             torch.load(PRETRAINED_GENERATOR_PATH, map_location=device)
#         )
#         print(f"Loaded pre-trained BC weights from {PRETRAINED_GENERATOR_PATH}")
#     else:
#         print(
#             f"Pre-trained BC weights not found at {PRETRAINED_GENERATOR_PATH}. "
#             "Training Kronos from scratch."
#         )

#     gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)
#     disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
#     disc_criterion = nn.BCEWithLogitsLoss()

#     print("Starting Training Loop...")

#     for episode in tqdm(range(1, NUM_EPISODES + 1), desc="Kronos Episodes"):
#         # --- PHASE 1: TRAIN THE DISCRIMINATOR ---
#         disc_optimizer.zero_grad()

#         # A. Expert batch (real)
#         expert_states, expert_actions, expert_contexts = next(iter(expert_dataloader))
#         expert_states = expert_states.to(device)
#         expert_actions = expert_actions.to(device)
#         expert_contexts = expert_contexts.to(device)

#         expert_action_embs = discriminator.get_action_embedding(
#             expert_actions, device
#         )
#         expert_logits, _ = discriminator(
#             expert_states, expert_action_embs, expert_contexts
#         )

#         # B. Policy batch (generated)
#         policy_states, policy_actions, policy_contexts = [], [], []

#         for _ in range(BATCH_SIZE):
#             state_obj = env.reset()
#             user_state_vec = state_to_vector(state_obj, env)

#             user_history_ids = env.train_df[
#                 env.train_df["userId"] == state_obj.user_id
#             ]["movieId"].tolist()

#             prec_candidates = get_precision_recommendations(
#                 state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL
#             )
#             disc_candidates = get_discovery_recommendations(
#                 user_history_ids, n=NUM_CANDIDATES_PER_TOOL
#             )
#             candidate_pool_ids = prec_candidates + disc_candidates
#             if len(candidate_pool_ids) < NUM_CANDIDATES:
#                 candidate_pool_ids.extend(
#                     prec_candidates[: NUM_CANDIDATES - len(candidate_pool_ids)]
#                 )

#             candidate_embs = torch.FloatTensor(
#                 [
#                     discriminator.movie_embeddings.get(
#                         mid, np.zeros(EMBEDDING_DIM)
#                     )
#                     for mid in candidate_pool_ids
#                 ]
#             ).unsqueeze(0).to(device)

#             with torch.no_grad():
#                 action_indices, _ = generator.choose_actions(
#                     torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
#                     candidate_embs,
#                 )

#             random_step = np.random.randint(0, SLATE_SIZE)

#             history_so_far_embs = []
#             for i in range(random_step):
#                 action_id = candidate_pool_ids[action_indices[0, i].item()]
#                 if action_id in discriminator.movie_embeddings:
#                     history_so_far_embs.append(discriminator.movie_embeddings[action_id])

#             if not history_so_far_embs:
#                 context = np.zeros(EMBEDDING_DIM)
#             else:
#                 context = np.mean(history_so_far_embs, axis=0)

#             action_id = candidate_pool_ids[action_indices[0, random_step].item()]

#             policy_states.append(user_state_vec)
#             policy_actions.append(action_id)
#             policy_contexts.append(context)

#         policy_states = torch.FloatTensor(np.array(policy_states)).to(device)
#         policy_actions = torch.LongTensor(np.array(policy_actions)).to(device)
#         policy_contexts = torch.FloatTensor(np.array(policy_contexts)).to(device)

#         policy_action_embs = discriminator.get_action_embedding(
#             policy_actions, device
#         )
#         policy_logits, _ = discriminator(
#             policy_states, policy_action_embs, policy_contexts
#         )

#         disc_loss = disc_criterion(
#             expert_logits, torch.ones_like(expert_logits)
#         ) + disc_criterion(policy_logits, torch.zeros_like(policy_logits))
#         disc_loss.backward()
#         disc_optimizer.step()

#         # --- PHASE 2: TRAIN THE GENERATOR (with Diversity Regularization) ---
#         gen_optimizer.zero_grad()

#         state_obj = env.reset()
#         user_state_vec = state_to_vector(state_obj, env)

#         user_history_ids = env.train_df[
#             env.train_df["userId"] == state_obj.user_id
#         ]["movieId"].tolist()

#         prec_candidates = get_precision_recommendations(
#             state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL
#         )
#         disc_candidates = get_discovery_recommendations(
#             user_history_ids, n=NUM_CANDIDATES_PER_TOOL
#         )
#         candidate_pool_ids = prec_candidates + disc_candidates
#         if len(candidate_pool_ids) < NUM_CANDIDATES:
#             candidate_pool_ids.extend(
#                 prec_candidates[: NUM_CANDIDATES - len(candidate_pool_ids)]
#             )

#         candidate_embs = torch.FloatTensor(
#             [
#                 discriminator.movie_embeddings.get(
#                     mid, np.zeros(EMBEDDING_DIM)
#                 )
#                 for mid in candidate_pool_ids
#             ]
#         ).unsqueeze(0).to(device)

#         action_indices, log_probs = generator.choose_actions(
#             torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
#             candidate_embs,
#         )

#         rewards = []
#         history_so_far_embs_gen = []

#         with torch.no_grad():
#             for i in range(SLATE_SIZE):
#                 if not history_so_far_embs_gen:
#                     slate_context = torch.zeros(1, EMBEDDING_DIM).to(device)
#                 else:
#                     slate_context = torch.mean(
#                         torch.stack(history_so_far_embs_gen), dim=0
#                     ).unsqueeze(0)

#                 # Diversity penalty
#                 action_idx_step = action_indices[:, i]
#                 current_action_emb = torch.gather(
#                     candidate_embs,
#                     1,
#                     action_idx_step.unsqueeze(-1)
#                     .unsqueeze(-1)
#                     .expand(-1, -1, EMBEDDING_DIM),
#                 ).squeeze(1)

#                 ctx_norm = torch.nn.functional.normalize(
#                     slate_context, p=2, dim=1
#                 )
#                 act_norm = torch.nn.functional.normalize(
#                     current_action_emb, p=2, dim=1
#                 )
#                 cosine_sim = torch.sum(ctx_norm * act_norm, dim=1)
#                 diversity_penalty = cosine_sim * DIVERSITY_LAMBDA

#                 # Adversarial reward
#                 action_emb = current_action_emb
#                 _, raw_step_reward = discriminator(
#                     torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
#                     action_emb,
#                     slate_context,
#                 )

#                 final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
#                 rewards.append(final_step_reward)

#                 chosen_movie_id = candidate_pool_ids[action_idx_step.item()]
#                 if chosen_movie_id in discriminator.movie_embeddings:
#                     history_so_far_embs_gen.append(
#                         torch.from_numpy(
#                             discriminator.movie_embeddings[chosen_movie_id]
#                         ).to(device)
#                     )

#         rewards = torch.cat(rewards, dim=1)
#         gen_loss = -torch.mean(log_probs * rewards.detach())
#         gen_loss.backward()
#         gen_optimizer.step()

#         if episode % SAVE_EVERY == 0:
#             print(
#                 f"\nEpisode {episode}: Gen Loss: {gen_loss.item():.4f}, "
#                 f"Disc Loss: {disc_loss.item():.4f}"
#             )
#             torch.save(
#                 generator.state_dict(),
#                 os.path.join(
#                     MODEL_SAVE_DIR,
#                     f"generator_kronos_episode_{episode}.pth",
#                 ),
#             )
#             torch.save(
#                 discriminator.state_dict(),
#                 os.path.join(
#                     MODEL_SAVE_DIR,
#                     f"discriminator_kronos_episode_{episode}.pth",
#                 ),
#             )

#     print("Kronos ML-1M training finished.")




#!/usr/bin/env python3
# train_kronos_ml1m.py — FINAL VERSION

import os
import sys
import random          # ← ADDED
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
)
from train_composition_agent import state_to_vector

# --- CONFIGURATION ---
NUM_EPISODES      = 20000
SAVE_EVERY        = 1000
GEN_LR            = 1e-4
DISC_LR           = 1e-5
BATCH_SIZE        = 64
GAMMA             = 0.99
STATE_SIZE        = 389
EMBEDDING_DIM     = 384
HIDDEN_DIM        = 256
SLATE_SIZE        = 10
NUM_CANDIDATES    = 40
DIVERSITY_LAMBDA  = 0.5
GRAD_CLIP_NORM    = 1.0

MODEL_SAVE_DIR            = 'artifacts/models_act3_kronos_ml1m'
EXPERT_SLATES_PATH        = 'artifacts/expert_slates_ml1m.csv'
PRETRAINED_GENERATOR_PATH = 'artifacts/models_act2/bc_baseline_agent_ml1m.pth'
ML1M_EMBEDDINGS_PATH      = 'artifacts/ml1m_movie_embeddings.pkl'


# --- EXPERT DATASET ---
class ExpertContextualDataset(Dataset):
    def __init__(self, train_df, expert_user_ids, env, movie_embeddings):
        self.transitions = []
        print("Processing expert histories into (s, a, context) transitions...")

        for user_id in tqdm(expert_user_ids, desc="Processing experts"):
            history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
            if len(history) < 2:
                continue

            history_embs = []
            state_obj = UserState(user_id=user_id)

            for i in range(1, len(history)):
                prev_movie_id = history.iloc[i - 1]['movieId']
                if prev_movie_id in movie_embeddings:
                    history_embs.append(movie_embeddings[prev_movie_id])

                slate_context = (
                    np.mean(history_embs, axis=0)
                    if history_embs
                    else np.zeros(EMBEDDING_DIM)
                )

                prev_history = history.iloc[:i]
                state_obj.rating_count = len(prev_history)
                state_obj.avg_rating = float(prev_history['rating'].mean())
                state_obj.recent_history_ids = prev_history.tail(5)['movieId'].tolist()
                state_vec = state_to_vector(state_obj, env)

                action = history.iloc[i]['movieId']
                self.transitions.append((state_vec, action, slate_context))

        print(f"Total expert transitions: {len(self.transitions):,}")

    def __len__(self):
        return len(self.transitions)

    def __getitem__(self, idx):
        s, a, c = self.transitions[idx]
        return (
            torch.FloatTensor(s),
            torch.tensor(a, dtype=torch.long),
            torch.FloatTensor(c),
        )


# --- CANDIDATE POOL BUILDER ---
def build_candidate_pool(user_id, user_history_ids, movie_embeddings, device):
    bpr_all     = get_precision_recommendations(user_id, n=120) or []
    bpr_primary = bpr_all[:20]
    bpr_padding = bpr_all[20:]
    sbert_cands = get_discovery_recommendations(user_history_ids[-5:], n=20) or []

    seen = set()
    pool = []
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


# --- MAIN ---
if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- KRONOS (ML-1M) TRAINING INITIATED ---")
    print(f"Device          : {device}")
    print(f"Diversity λ     : {DIVERSITY_LAMBDA}")
    print(f"Embeddings      : {ML1M_EMBEDDINGS_PATH}")
    print(f"Save dir        : {MODEL_SAVE_DIR}")

    env = SlateRecSimEnvironmentML1M()

    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA,
        embedding_path=ML1M_EMBEDDINGS_PATH
    ).to(device)

    slates_df       = pd.read_csv(EXPERT_SLATES_PATH)
    expert_user_ids = slates_df['userId'].unique()
    expert_dataset  = ExpertContextualDataset(
        env.train_df, expert_user_ids, env, discriminator.movie_embeddings
    )
    expert_dataloader = DataLoader(
        expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    generator = SlateGenerator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
    ).to(device)

    if os.path.exists(PRETRAINED_GENERATOR_PATH):
        generator.load_state_dict(
            torch.load(PRETRAINED_GENERATOR_PATH, map_location=device, weights_only=True)
        )
        print(f"✅ BC warm start loaded from {PRETRAINED_GENERATOR_PATH}")
    else:
        print("⚠️  BC weights not found — training from scratch.")

    gen_optimizer  = optim.Adam(generator.parameters(),     lr=GEN_LR)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LR)
    disc_criterion = nn.BCEWithLogitsLoss()

    reward_baseline   = 0.0
    baseline_momentum = 0.99

    expert_iter = iter(expert_dataloader)

    print("Starting training loop...")

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc="Kronos ML-1M"):

        # === PHASE 1: TRAIN DISCRIMINATOR ===
        disc_optimizer.zero_grad()

        try:
            expert_states, expert_actions, expert_contexts = next(expert_iter)
        except StopIteration:
            expert_iter = iter(expert_dataloader)
            expert_states, expert_actions, expert_contexts = next(expert_iter)

        expert_states   = expert_states.to(device)
        expert_actions  = expert_actions.to(device)
        expert_contexts = expert_contexts.to(device)

        expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
        expert_logits, _   = discriminator(expert_states, expert_action_embs, expert_contexts)

        policy_states, policy_actions, policy_contexts = [], [], []

        for _ in range(BATCH_SIZE):
            state_obj        = env.reset()
            user_state_vec   = state_to_vector(state_obj, env)
            user_history_ids = (
                env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()
            )

            pool_ids, cand_embs = build_candidate_pool(
                state_obj.user_id, user_history_ids,
                discriminator.movie_embeddings, device
            )

            with torch.no_grad():
                action_indices, _ = generator.choose_actions(
                    torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
                    cand_embs,
                    deterministic=False,
                )

            random_step    = np.random.randint(0, SLATE_SIZE)
            history_so_far = []
            for i in range(random_step):
                mid = pool_ids[action_indices[0, i].item()]
                if mid in discriminator.movie_embeddings:
                    history_so_far.append(discriminator.movie_embeddings[mid])

            context   = np.mean(history_so_far, axis=0) if history_so_far else np.zeros(EMBEDDING_DIM)
            action_id = pool_ids[action_indices[0, random_step].item()]

            policy_states.append(user_state_vec)
            policy_actions.append(action_id)
            policy_contexts.append(context)

        policy_states   = torch.FloatTensor(np.array(policy_states)).to(device)
        policy_actions  = torch.LongTensor(np.array(policy_actions)).to(device)
        policy_contexts = torch.FloatTensor(np.array(policy_contexts)).to(device)

        policy_action_embs = discriminator.get_action_embedding(policy_actions, device)
        policy_logits, _   = discriminator(policy_states, policy_action_embs, policy_contexts)

        disc_loss = (
            disc_criterion(expert_logits, torch.ones_like(expert_logits)) +
            disc_criterion(policy_logits, torch.zeros_like(policy_logits))
        )
        disc_loss.backward()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), GRAD_CLIP_NORM)
        disc_optimizer.step()

        # === PHASE 2: TRAIN GENERATOR ===
        gen_optimizer.zero_grad()

        state_obj        = env.reset()
        user_state_vec   = state_to_vector(state_obj, env)
        user_history_ids = (
            env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()
        )

        pool_ids, cand_embs = build_candidate_pool(
            state_obj.user_id, user_history_ids,
            discriminator.movie_embeddings, device
        )

        action_indices, log_probs = generator.choose_actions(
            torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
            cand_embs,
            deterministic=False,
        )

        rewards                 = []
        history_so_far_embs_gen = []

        with torch.no_grad():
            for i in range(SLATE_SIZE):
                action_idx_step = action_indices[:, i]
                action_emb = torch.gather(
                    cand_embs, 1,
                    action_idx_step.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, EMBEDDING_DIM)
                ).squeeze(1)

                slate_context = (
                    torch.zeros(1, EMBEDDING_DIM, device=device)
                    if not history_so_far_embs_gen
                    else torch.mean(torch.stack(history_so_far_embs_gen), dim=0).unsqueeze(0)
                )

                ctx_norm = torch.nn.functional.normalize(slate_context, p=2, dim=1)
                act_norm = torch.nn.functional.normalize(action_emb,    p=2, dim=1)
                diversity_penalty = torch.sum(ctx_norm * act_norm, dim=1) * DIVERSITY_LAMBDA

                _, raw_step_reward = discriminator(
                    torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
                    action_emb,
                    slate_context,
                )

                final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
                rewards.append(final_step_reward)

                chosen_mid = pool_ids[action_idx_step.item()]
                if chosen_mid in discriminator.movie_embeddings:
                    history_so_far_embs_gen.append(
                        torch.from_numpy(discriminator.movie_embeddings[chosen_mid])
                        .float().to(device)
                    )

        rewards     = torch.cat(rewards, dim=1)
        reward_mean = rewards.mean().item()

        # Compute advantage with OLD baseline, then update baseline
        advantage       = rewards - reward_baseline
        reward_baseline = baseline_momentum * reward_baseline + (1.0 - baseline_momentum) * reward_mean

        gen_loss = -torch.mean(log_probs * advantage.detach())
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), GRAD_CLIP_NORM)
        gen_optimizer.step()

        if episode % SAVE_EVERY == 0:
            tqdm.write(
                f"Episode {episode:6d} | Gen Loss: {gen_loss.item():.4f} | "
                f"Disc Loss: {disc_loss.item():.4f} | Reward: {reward_mean:.4f} | "
                f"Baseline: {reward_baseline:.4f}"
            )
            torch.save(
                generator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'generator_kronos_episode_{episode}.pth')
            )
            torch.save(
                discriminator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_episode_{episode}.pth')
            )
            tqdm.write(f"  ✓ Checkpoints saved — episode {episode}")

    print("Kronos ML-1M training complete.")
