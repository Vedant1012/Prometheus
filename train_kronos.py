
# #!/usr/bin/env python3
# """
# train_kronos.py
# KRONOS: AIRL + Diversity Regularization — MovieLens-25M

# Bugs fixed vs original:
#   1. BC warm start path corrected (_25m suffix)
#   2. expert_iter created ONCE outside loop — discriminator sees full dataset
#   3. REINFORCE baseline (running mean, momentum=0.99) — reduces gradient variance
#   4. Candidate pool deduplication — mirrors eval pool construction exactly
#   5. action_idx_step hoisted before if/else — fixes NameError at episode 1,
#      eliminates double torch.gather, correct diversity penalty at step 0
#   6. weights_only=True in torch.load — PyTorch 2.6 compatible
#   7. clip_grad_norm_(max_norm=1.0) on both generator and discriminator
#   8. .float() on torch.from_numpy — prevents float64 dtype crash at step 1
#   9. Empty pool guard — cold-start user fallback
#  10. Save confirmation print restored
# """

# import os, sys
# import numpy as np
# from tqdm import tqdm

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import pandas as pd
# from torch.utils.data import DataLoader, Dataset

# sys.path.insert(0, os.getcwd())

# from src.environments.slate_env import SlateRecSimEnvironment, UserState
# from src.imitation_learning.generator import SlateGenerator
# from src.imitation_learning.airl_discriminator import AIRLDiscriminator
# from src.utils.candidate_generators import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
# )
# from train_composition_agent import state_to_vector

# # ══════════════════════════════════════════════════════════════════════════════
# # CONFIGURATION
# # ══════════════════════════════════════════════════════════════════════════════
# NUM_EPISODES        = 20000
# SAVE_EVERY          = 1000
# GEN_LEARNING_RATE   = 1e-4
# DISC_LEARNING_RATE  = 1e-5
# BATCH_SIZE          = 64
# GAMMA               = 0.99

# STATE_SIZE              = 389
# EMBEDDING_DIM           = 384
# HIDDEN_DIM              = 256
# SLATE_SIZE              = 10
# NUM_CANDIDATES_PER_TOOL = 20
# NUM_CANDIDATES          = NUM_CANDIDATES_PER_TOOL * 2   # 40

# MODEL_SAVE_DIR            = 'artifacts/models_act3_kronos'
# EXPERT_SLATES_PATH        = 'artifacts/expert_slates.csv'
# PRETRAINED_GENERATOR_PATH = 'artifacts/models_act2/bc_baseline_agent_25m.pth'

# DIVERSITY_LAMBDA = 0.5
# GRAD_CLIP_NORM   = 1.0


# # ══════════════════════════════════════════════════════════════════════════════
# # EXPERT DATASET
# # ══════════════════════════════════════════════════════════════════════════════
# class ExpertContextualDataset(Dataset):
#     """
#     Builds (state, action, context) transitions from expert interaction histories.
#     """
#     def __init__(self, train_df, expert_user_ids, env, movie_embeddings):
#         self.transitions = []
#         print('Processing expert histories into (s, a, context) transitions...')

#         for user_id in tqdm(expert_user_ids, desc='Processing experts'):
#             history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
#             if len(history) < 2:
#                 continue

#             history_embs = []
#             state_obj    = UserState(user_id=user_id)

#             for i in range(1, len(history)):
#                 prev_movie_id = history.iloc[i - 1]['movieId']
#                 if prev_movie_id in movie_embeddings:
#                     history_embs.append(movie_embeddings[prev_movie_id])

#                 slate_context = (
#                     np.mean(history_embs, axis=0)
#                     if history_embs
#                     else np.zeros(EMBEDDING_DIM)
#                 )

#                 prev_history                 = history.iloc[:i]
#                 state_obj.rating_count       = len(prev_history)
#                 state_obj.avg_rating         = float(prev_history['rating'].mean())
#                 state_obj.recent_history_ids = prev_history.tail(5)['movieId'].tolist()
#                 state_vec = state_to_vector(state_obj, env)

#                 action = history.iloc[i]['movieId']
#                 self.transitions.append((state_vec, action, slate_context))

#         print(f'Total expert transitions: {len(self.transitions):,}')

#     def __len__(self):
#         return len(self.transitions)

#     def __getitem__(self, idx):
#         s, a, c = self.transitions[idx]
#         return (
#             torch.FloatTensor(s),
#             torch.tensor(a, dtype=torch.long),
#             torch.FloatTensor(c),
#         )


# # ══════════════════════════════════════════════════════════════════════════════
# # CANDIDATE POOL BUILDER
# # ══════════════════════════════════════════════════════════════════════════════
# def build_candidate_pool(user_id, user_history_ids, movie_embeddings, device):
#     """
#     Deduped 40-item pool in natural BPR+SBERT order.
#     Mirrors eval pool construction exactly.
#     Falls back to random embedding-dict movies on cold-start users.
#     """
#     bpr_all     = get_precision_recommendations(user_id, n=120) or []
#     bpr_primary = bpr_all[:20]
#     bpr_padding = bpr_all[20:]
#     sbert_cands = get_discovery_recommendations(
#         user_history_ids[-5:], n=20
#     ) or []

#     seen, pool = set(), []
#     for mid in bpr_primary + sbert_cands + bpr_padding:
#         if mid not in seen:
#             seen.add(mid)
#             pool.append(mid)
#         if len(pool) == NUM_CANDIDATES:
#             break

#     # Pad with first item if short (non-cold-start)
#     while len(pool) < NUM_CANDIDATES and len(pool) > 0:
#         pool.append(pool[0])

#     # Cold-start guard — both BPR and SBERT returned empty
#     if len(pool) == 0:
#         pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

#     zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
#     embs = torch.FloatTensor(
#         np.stack([movie_embeddings.get(mid, zero_vec) for mid in pool])
#     ).unsqueeze(0).to(device)   # (1, 40, 384)

#     return pool, embs


# # ══════════════════════════════════════════════════════════════════════════════
# # MAIN TRAINING LOOP
# # ══════════════════════════════════════════════════════════════════════════════
# if __name__ == '__main__':
#     os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

#     device = torch.device(
#         'cuda' if torch.cuda.is_available()  else
#         'mps'  if torch.backends.mps.is_available() else
#         'cpu'
#     )
#     print(f'--- KRONOS TRAINING INITIATED ---')
#     print(f'Device          : {device}')
#     print(f'Diversity λ     : {DIVERSITY_LAMBDA}')
#     print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

#     env           = SlateRecSimEnvironment()
#     discriminator = AIRLDiscriminator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
#     ).to(device)

#     # ── Expert dataset ────────────────────────────────────────────────────
#     slates_df       = pd.read_csv(EXPERT_SLATES_PATH)
#     expert_user_ids = slates_df['userId'].unique()
#     expert_dataset  = ExpertContextualDataset(
#         env.train_df, expert_user_ids, env, discriminator.movie_embeddings
#     )
#     expert_dataloader = DataLoader(
#         expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
#     )

#     # ── Generator with BC warm start ──────────────────────────────────────
#     generator = SlateGenerator(
#         STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#     ).to(device)

#     if os.path.exists(PRETRAINED_GENERATOR_PATH):
#         generator.load_state_dict(
#             torch.load(
#                 PRETRAINED_GENERATOR_PATH,
#                 map_location=device,
#                 weights_only=True,
#             )
#         )
#         print(f'✅ BC warm start loaded from {PRETRAINED_GENERATOR_PATH}')
#     else:
#         print(f'⚠️  BC weights not found — training from scratch.')

#     gen_optimizer  = optim.Adam(generator.parameters(),     lr=GEN_LEARNING_RATE)
#     disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
#     disc_criterion = nn.BCEWithLogitsLoss()

#     # ── REINFORCE running baseline ────────────────────────────────────────
#     reward_baseline   = 0.0
#     baseline_momentum = 0.99

#     # ── Expert iterator — created ONCE, reused across all episodes ────────
#     expert_iter = iter(expert_dataloader)

#     print('Starting training loop...')

#     for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Kronos Episodes'):

#         # ══════════════════════════════════════════════════════════════════
#         # PHASE 1 — TRAIN DISCRIMINATOR
#         # ══════════════════════════════════════════════════════════════════
#         disc_optimizer.zero_grad()

#         # A. Expert batch — advances through full dataset across episodes
#         try:
#             expert_states, expert_actions, expert_contexts = next(expert_iter)
#         except StopIteration:
#             expert_iter = iter(expert_dataloader)   # reshuffle when exhausted
#             expert_states, expert_actions, expert_contexts = next(expert_iter)

#         expert_states   = expert_states.to(device)
#         expert_actions  = expert_actions.to(device)
#         expert_contexts = expert_contexts.to(device)

#         expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
#         expert_logits, _   = discriminator(
#             expert_states, expert_action_embs, expert_contexts
#         )

#         # B. Policy batch
#         policy_states, policy_actions, policy_contexts = [], [], []

#         for _ in range(BATCH_SIZE):
#             state_obj        = env.reset()
#             user_state_vec   = state_to_vector(state_obj, env)
#             user_history_ids = env.train_df[
#                 env.train_df['userId'] == state_obj.user_id
#             ]['movieId'].tolist()

#             pool_ids, cand_embs = build_candidate_pool(
#                 state_obj.user_id, user_history_ids,
#                 discriminator.movie_embeddings, device
#             )

#             with torch.no_grad():
#                 action_indices, _ = generator.choose_actions(
#                     torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
#                     cand_embs,
#                     deterministic=False,
#                 )

#             random_step    = np.random.randint(0, SLATE_SIZE)
#             history_so_far = []
#             for i in range(random_step):
#                 mid = pool_ids[action_indices[0, i].item()]
#                 if mid in discriminator.movie_embeddings:
#                     history_so_far.append(discriminator.movie_embeddings[mid])

#             context   = (
#                 np.mean(history_so_far, axis=0)
#                 if history_so_far
#                 else np.zeros(EMBEDDING_DIM)
#             )
#             action_id = pool_ids[action_indices[0, random_step].item()]

#             policy_states.append(user_state_vec)
#             policy_actions.append(action_id)
#             policy_contexts.append(context)

#         policy_states   = torch.FloatTensor(np.array(policy_states)).to(device)
#         policy_actions  = torch.LongTensor(np.array(policy_actions)).to(device)
#         policy_contexts = torch.FloatTensor(np.array(policy_contexts)).to(device)

#         policy_action_embs = discriminator.get_action_embedding(policy_actions, device)
#         policy_logits, _   = discriminator(
#             policy_states, policy_action_embs, policy_contexts
#         )

#         disc_loss = (
#             disc_criterion(expert_logits, torch.ones_like(expert_logits))
#             + disc_criterion(policy_logits, torch.zeros_like(policy_logits))
#         )
#         disc_loss.backward()
#         torch.nn.utils.clip_grad_norm_(discriminator.parameters(), GRAD_CLIP_NORM)
#         disc_optimizer.step()

#         # ══════════════════════════════════════════════════════════════════
#         # PHASE 2 — TRAIN GENERATOR
#         # ══════════════════════════════════════════════════════════════════
#         gen_optimizer.zero_grad()

#         state_obj        = env.reset()
#         user_state_vec   = state_to_vector(state_obj, env)
#         user_history_ids = env.train_df[
#             env.train_df['userId'] == state_obj.user_id
#         ]['movieId'].tolist()

#         pool_ids, cand_embs = build_candidate_pool(
#             state_obj.user_id, user_history_ids,
#             discriminator.movie_embeddings, device
#         )

#         user_state_tensor         = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
#         action_indices, log_probs = generator.choose_actions(
#             user_state_tensor, cand_embs, deterministic=False
#         )

#         rewards                 = []
#         history_so_far_embs_gen = []

#         with torch.no_grad():
#             for i in range(SLATE_SIZE):

#                 # Hoisted before if/else — fixes i=0 NameError,
#                 # eliminates double gather, correct diversity at step 0
#                 action_idx_step = action_indices[:, i]
#                 action_emb = torch.gather(
#                     cand_embs, 1,
#                     action_idx_step.unsqueeze(-1).unsqueeze(-1).expand(
#                         -1, -1, EMBEDDING_DIM
#                     )
#                 ).squeeze(1)

#                 if not history_so_far_embs_gen:
#                     slate_context     = torch.zeros(1, EMBEDDING_DIM, device=device)
#                     diversity_penalty = torch.zeros(1, device=device)
#                 else:
#                     slate_context = torch.mean(
#                         torch.stack(history_so_far_embs_gen), dim=0
#                     ).unsqueeze(0)

#                     ctx_norm          = torch.nn.functional.normalize(
#                         slate_context, p=2, dim=1
#                     )
#                     act_norm          = torch.nn.functional.normalize(
#                         action_emb, p=2, dim=1
#                     )
#                     cosine_sim        = torch.sum(ctx_norm * act_norm, dim=1)
#                     diversity_penalty = cosine_sim * DIVERSITY_LAMBDA

#                 _, raw_step_reward = discriminator(
#                     user_state_tensor, action_emb, slate_context
#                 )
#                 final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
#                 rewards.append(final_step_reward)

#                 chosen_mid = pool_ids[action_idx_step.item()]
#                 if chosen_mid in discriminator.movie_embeddings:
#                     history_so_far_embs_gen.append(
#                         torch.from_numpy(
#                             discriminator.movie_embeddings[chosen_mid]
#                         ).float().to(device)   # ← .float() prevents float64 dtype crash
#                     )

#         rewards = torch.cat(rewards, dim=1)   # (1, SLATE_SIZE)

#         reward_mean     = rewards.mean().item()
#         reward_baseline = (
#             baseline_momentum * reward_baseline
#             + (1.0 - baseline_momentum) * reward_mean
#         )
#         advantage = rewards - reward_baseline

#         gen_loss = -torch.mean(log_probs * advantage.detach())
#         gen_loss.backward()
#         torch.nn.utils.clip_grad_norm_(generator.parameters(), GRAD_CLIP_NORM)
#         gen_optimizer.step()

#         # ── Checkpoint ────────────────────────────────────────────────────
#         if episode % SAVE_EVERY == 0:
#             tqdm.write(
#                 f'Episode {episode:>6} | '
#                 f'Gen Loss: {gen_loss.item():.4f} | '
#                 f'Disc Loss: {disc_loss.item():.4f} | '
#                 f'Reward: {reward_mean:.4f} | '
#                 f'Baseline: {reward_baseline:.4f}'
#             )
#             torch.save(
#                 generator.state_dict(),
#                 os.path.join(MODEL_SAVE_DIR, f'generator_kronos_episode_{episode}.pth')
#             )
#             torch.save(
#                 discriminator.state_dict(),
#                 os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_episode_{episode}.pth')
#             )
#             tqdm.write(f'  ✓ Checkpoints saved — episode {episode}')





#!/usr/bin/env python3
"""
train_kronos.py
KRONOS: Adversarial IL + Diversity Regularization — MovieLens-25M

Bugs fixed vs original:
  1.  BC warm start path corrected (_25m suffix)
  2.  expert_iter created ONCE outside loop — discriminator sees full dataset
  3.  REINFORCE baseline (running mean, momentum=0.99) — reduces gradient variance
  4.  Candidate pool deduplication — mirrors eval pool construction exactly
  5.  action_idx_step hoisted before if/else — fixes NameError at episode 1,
      eliminates double torch.gather, correct diversity penalty at step 0
  6.  weights_only=True in torch.load — PyTorch 2.6 compatible
  7.  clip_grad_norm_(max_norm=1.0) on both generator and discriminator
  8.  .float() on torch.from_numpy — prevents float64 dtype crash at step 1
  9.  Empty pool guard — cold-start user fallback
  10. Save confirmation print restored
  11. ExpertContextualDataset stores next_state — true AIRL shaping γ·φ(s')-φ(s)
      next_state = state at transition i+1 (episode-level, not intra-slate)
  12. log_pi from generator passed in Phase 1 (policy) and Phase 2 — AIRL objective
      Expert log_pi omitted (human demonstrations — no policy to evaluate)
  13. generator_reward = f(s,a,s') in Phase 2 — full shaped reward for policy opt
"""

import os, sys
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset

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
NUM_EPISODES        = 20000
SAVE_EVERY          = 1000
GEN_LEARNING_RATE   = 1e-4
DISC_LEARNING_RATE  = 1e-5
BATCH_SIZE          = 64
GAMMA               = 0.99

STATE_SIZE              = 389
EMBEDDING_DIM           = 384
HIDDEN_DIM              = 256
SLATE_SIZE              = 10
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES          = NUM_CANDIDATES_PER_TOOL * 2   # 40

MODEL_SAVE_DIR            = 'artifacts/models_act3_kronos_v2'
EXPERT_SLATES_PATH        = 'artifacts/expert_slates.csv'
PRETRAINED_GENERATOR_PATH = 'artifacts/models_act2/bc_baseline_agent_25m.pth'

DIVERSITY_LAMBDA = 0.5
GRAD_CLIP_NORM   = 1.0


# ══════════════════════════════════════════════════════════════════════════════
# EXPERT DATASET
# ══════════════════════════════════════════════════════════════════════════════
class ExpertContextualDataset(Dataset):
    """
    Builds (state, action, context, next_state) transitions from expert histories.

    next_state definition (Fu et al., 2018 applied to sequential recommendation):
      s' = state of the same user at transition i+1.
      This is the episode-level definition — it captures long-term preference
      shift without requiring intra-slate MDP transitions.

    Pre-computes all user state vectors in a first pass, then pairs consecutive
    states as (s_t, s_{t+1}) for the AIRL shaping term γ·h(s') - h(s).
    For the final transition of each user: s' = s (no shaping, documented).
    """
    def __init__(self, train_df, expert_user_ids, env, movie_embeddings):
        self.transitions = []
        print("Processing expert histories into (s, a, context, s') transitions...")

        for user_id in tqdm(expert_user_ids, desc='Processing experts'):
            history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
            if len(history) < 2:
                continue

            # ── Pass 1: pre-compute all state vectors for this user ───────
            # all_state_vecs[k] = state built from history.iloc[:k]
            # Indices 0..len(history) — we need i+1 for the last transition
            all_state_vecs = []
            state_obj = UserState(user_id=user_id)
            for k in range(len(history) + 1):
                prev_history = history.iloc[:k]
                state_obj.rating_count       = len(prev_history)
                state_obj.avg_rating         = (
                    float(prev_history['rating'].mean()) if len(prev_history) > 0 else 0.0
                )
                state_obj.recent_history_ids = prev_history.tail(5)['movieId'].tolist()
                all_state_vecs.append(state_to_vector(state_obj, env))

            # ── Pass 2: build transitions with next_state ─────────────────
            history_embs = []
            for i in range(1, len(history)):
                prev_movie_id = history.iloc[i - 1]['movieId']
                if prev_movie_id in movie_embeddings:
                    history_embs.append(movie_embeddings[prev_movie_id])

                slate_context = (
                    np.mean(history_embs, axis=0)
                    if history_embs
                    else np.zeros(EMBEDDING_DIM)
                )

                state_vec      = all_state_vecs[i]      # h.iloc[:i]
                next_state_vec = all_state_vecs[i + 1]  # h.iloc[:i+1] — always valid

                action = history.iloc[i]['movieId']
                self.transitions.append((state_vec, action, slate_context, next_state_vec))

        print(f"Total expert transitions: {len(self.transitions):,}")

    def __len__(self):
        return len(self.transitions)

    def __getitem__(self, idx):
        s, a, c, s_next = self.transitions[idx]
        return (
            torch.FloatTensor(s),
            torch.tensor(a, dtype=torch.long),
            torch.FloatTensor(c),
            torch.FloatTensor(s_next),
        )


# ══════════════════════════════════════════════════════════════════════════════
# CANDIDATE POOL BUILDER  (unchanged)
# ══════════════════════════════════════════════════════════════════════════════
def build_candidate_pool(user_id, user_history_ids, movie_embeddings, device):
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

    if len(pool) == 0:
        pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(
        np.stack([movie_embeddings.get(mid, zero_vec) for mid in pool])
    ).unsqueeze(0).to(device)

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
    print('--- KRONOS TRAINING INITIATED (TRUE AIRL) ---')
    print(f'Device          : {device}')
    print(f'Diversity λ     : {DIVERSITY_LAMBDA}')
    print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

    env           = SlateRecSimEnvironment()
    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
    ).to(device)

    # ── Expert dataset ────────────────────────────────────────────────────
    slates_df       = pd.read_csv(EXPERT_SLATES_PATH)
    expert_user_ids = slates_df['userId'].unique()
    expert_dataset  = ExpertContextualDataset(
        env.train_df, expert_user_ids, env, discriminator.movie_embeddings
    )
    expert_dataloader = DataLoader(
        expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    # ── Generator with BC warm start ──────────────────────────────────────
    generator = SlateGenerator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
    ).to(device)

    if os.path.exists(PRETRAINED_GENERATOR_PATH):
        generator.load_state_dict(
            torch.load(
                PRETRAINED_GENERATOR_PATH,
                map_location=device,
                weights_only=True,
            )
        )
        print(f'✅ BC warm start loaded from {PRETRAINED_GENERATOR_PATH}')
    else:
        print('⚠️  BC weights not found — training from scratch.')

    gen_optimizer  = optim.Adam(generator.parameters(),     lr=GEN_LEARNING_RATE)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
    disc_criterion = nn.BCEWithLogitsLoss()

    reward_baseline   = 0.0
    baseline_momentum = 0.99

    expert_iter = iter(expert_dataloader)

    print('Starting training loop...')

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Kronos Episodes'):

        # ══════════════════════════════════════════════════════════════════
        # PHASE 1 — TRAIN DISCRIMINATOR
        # ══════════════════════════════════════════════════════════════════
        disc_optimizer.zero_grad()

        # A. Expert batch — next_state now included from dataset
        try:
            expert_states, expert_actions, expert_contexts, expert_next_states = next(expert_iter)
        except StopIteration:
            expert_iter = iter(expert_dataloader)
            expert_states, expert_actions, expert_contexts, expert_next_states = next(expert_iter)

        expert_states      = expert_states.to(device)
        expert_actions     = expert_actions.to(device)
        expert_contexts    = expert_contexts.to(device)
        expert_next_states = expert_next_states.to(device)

        expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
        # log_pi=None for expert: human demonstrations have no policy to evaluate.
        # Shaping term γ·h(s')-h(s) is correct via expert_next_states.
        expert_logits, _ = discriminator(
            expert_states, expert_action_embs, expert_contexts,
            next_state=expert_next_states,
            log_pi=None,
        )

        # B. Policy batch — collect log_pi for each sampled step
        policy_states, policy_actions, policy_contexts, policy_log_pis = [], [], [], []

        for _ in range(BATCH_SIZE):
            state_obj        = env.reset()
            user_state_vec   = state_to_vector(state_obj, env)
            user_history_ids = env.train_df[
                env.train_df['userId'] == state_obj.user_id
            ]['movieId'].tolist()

            pool_ids, cand_embs = build_candidate_pool(
                state_obj.user_id, user_history_ids,
                discriminator.movie_embeddings, device
            )

            with torch.no_grad():
                action_indices, log_probs_all = generator.choose_actions(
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

            context   = (
                np.mean(history_so_far, axis=0)
                if history_so_far
                else np.zeros(EMBEDDING_DIM)
            )
            action_id = pool_ids[action_indices[0, random_step].item()]
            log_pi    = log_probs_all[0, random_step].item()

            policy_states.append(user_state_vec)
            policy_actions.append(action_id)
            policy_contexts.append(context)
            policy_log_pis.append(log_pi)

        policy_states   = torch.FloatTensor(np.array(policy_states)).to(device)
        policy_actions  = torch.LongTensor(np.array(policy_actions)).to(device)
        policy_contexts = torch.FloatTensor(np.array(policy_contexts)).to(device)
        # shape (BATCH_SIZE, 1) — BCEWithLogitsLoss expects same shape as logits
        policy_log_pis  = torch.FloatTensor(np.array(policy_log_pis)).unsqueeze(1).to(device)

        policy_action_embs = discriminator.get_action_embedding(policy_actions, device)
        # next_state=None for policy Phase 1 — no env step taken, shaping falls back to 0
        policy_logits, _ = discriminator(
            policy_states, policy_action_embs, policy_contexts,
            next_state=None,
            log_pi=policy_log_pis,
        )

        disc_loss = (
            disc_criterion(expert_logits, torch.ones_like(expert_logits))
            + disc_criterion(policy_logits, torch.zeros_like(policy_logits))
        )
        disc_loss.backward()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), GRAD_CLIP_NORM)
        disc_optimizer.step()

        # ══════════════════════════════════════════════════════════════════
        # PHASE 2 — TRAIN GENERATOR
        # ══════════════════════════════════════════════════════════════════
        gen_optimizer.zero_grad()

        state_obj        = env.reset()
        user_state_vec   = state_to_vector(state_obj, env)
        user_history_ids = env.train_df[
            env.train_df['userId'] == state_obj.user_id
        ]['movieId'].tolist()

        pool_ids, cand_embs = build_candidate_pool(
            state_obj.user_id, user_history_ids,
            discriminator.movie_embeddings, device
        )

        user_state_tensor         = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
        action_indices, log_probs = generator.choose_actions(
            user_state_tensor, cand_embs, deterministic=False
        )

        rewards                 = []
        history_so_far_embs_gen = []

        with torch.no_grad():
            for i in range(SLATE_SIZE):

                action_idx_step = action_indices[:, i]
                action_emb = torch.gather(
                    cand_embs, 1,
                    action_idx_step.unsqueeze(-1).unsqueeze(-1).expand(
                        -1, -1, EMBEDDING_DIM
                    )
                ).squeeze(1)

                if not history_so_far_embs_gen:
                    slate_context     = torch.zeros(1, EMBEDDING_DIM, device=device)
                    diversity_penalty = torch.zeros(1, device=device)
                else:
                    slate_context = torch.mean(
                        torch.stack(history_so_far_embs_gen), dim=0
                    ).unsqueeze(0)

                    ctx_norm          = torch.nn.functional.normalize(slate_context, p=2, dim=1)
                    act_norm          = torch.nn.functional.normalize(action_emb,    p=2, dim=1)
                    cosine_sim        = torch.sum(ctx_norm * act_norm, dim=1)
                    diversity_penalty = cosine_sim * DIVERSITY_LAMBDA

                # log_pi for this slate step: shape (1, 1)
                log_pi_step = log_probs[:, i:i+1].detach()

                # next_state: episode-level approximation — user_state_tensor unchanged
                # within a single slate rollout. Shaping term ≈ (γ-1)·φ(s) ≈ -0.01·φ(s).
                # Primary reward signal is g(s,a,ctx); shaping is a small regularizer here.
                _, raw_step_reward = discriminator(
                    user_state_tensor, action_emb, slate_context,
                    next_state=user_state_tensor,
                    log_pi=log_pi_step,
                )
                final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
                rewards.append(final_step_reward)

                chosen_mid = pool_ids[action_idx_step.item()]
                if chosen_mid in discriminator.movie_embeddings:
                    history_so_far_embs_gen.append(
                        torch.from_numpy(
                            discriminator.movie_embeddings[chosen_mid]
                        ).float().to(device)
                    )

        rewards = torch.cat(rewards, dim=1)   # (1, SLATE_SIZE)

        reward_mean     = rewards.mean().item()
        reward_baseline = (
            baseline_momentum * reward_baseline
            + (1.0 - baseline_momentum) * reward_mean
        )
        advantage = rewards - reward_baseline

        gen_loss = -torch.mean(log_probs * advantage.detach())
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), GRAD_CLIP_NORM)
        gen_optimizer.step()

        # ── Checkpoint ────────────────────────────────────────────────────
        if episode % SAVE_EVERY == 0:
            tqdm.write(
                f'Episode {episode:>6} | '
                f'Gen Loss: {gen_loss.item():.4f} | '
                f'Disc Loss: {disc_loss.item():.4f} | '
                f'Reward: {reward_mean:.4f} | '
                f'Baseline: {reward_baseline:.4f}'
            )
            torch.save(
                generator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'generator_kronos_episode_{episode}.pth')
            )
            torch.save(
                discriminator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_episode_{episode}.pth')
            )
            tqdm.write(f'  ✓ Checkpoints saved — episode {episode}')

