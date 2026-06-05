#!/usr/bin/env python3
"""
train_kronos_nocontext_yelp.py
KRONOS No-Context ablation on Yelp.

Identical to train_kronos_yelp.py EXCEPT:
  - All context vectors c_t are zeroed out (both expert and policy)
  - The diversity penalty remains λ=0.5 but is always zero because
    slate_context is always the zero vector (cos(0, x) = 0)
  - Saves to artifacts/models_kronos_nocontext_yelp/

This isolates the contribution of the autoregressive context vector c_t
to discriminator precision, as reported in Section 5.3 of the paper.
"""

import os, sys
import numpy as np
from tqdm import tqdm
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.getcwd())

from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from src.utils.candidate_generators_yelp import (
    get_precision_recommendations,
    get_discovery_recommendations,
)
from train_composition_agent_yelp import state_to_vector


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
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

MODEL_SAVE_DIR            = 'artifacts/models_kronos_nocontext_yelp'
EXPERT_SLATES_PATH        = 'artifacts/yelp_expert_slates.csv'
PRETRAINED_GENERATOR_PATH = 'artifacts/models_bc_yelp/bc_baseline_agent_yelp.pth'

DIVERSITY_LAMBDA = 0.5     # value is irrelevant: cos(0_vec, x) = 0, so penalty is always 0
GRAD_CLIP_NORM   = 1.0


# ═══════════════════════════════════════════════════════════════
# EXPERT DATASET  (No-Context: all context vectors are ZERO)
# ═══════════════════════════════════════════════════════════════
class ExpertContextualDataset(Dataset):
    """
    Identical to train_kronos_yelp.py's dataset EXCEPT:
    slate_context is ALWAYS np.zeros(EMBEDDING_DIM).
    """
    def __init__(self, train_df, expert_user_ids, env, item_embeddings, item_id_to_idx):
        self.transitions = []
        print("Processing yelp expert histories (NO-CONTEXT ablation)...")

        for user_id in tqdm(expert_user_ids, desc='Processing experts'):
            history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
            if len(history) < 2:
                continue

            all_state_vecs = []
            state_obj = UserState(user_id=user_id)
            for k in range(len(history) + 1):
                prev_history = history.iloc[:k]
                state_obj.rating_count       = len(prev_history)
                state_obj.avg_rating         = (
                    float(prev_history['rating'].mean()) if len(prev_history) > 0 else 0.0
                )
                state_obj.recent_history_ids = prev_history.tail(5)['itemId'].tolist()
                all_state_vecs.append(state_to_vector(state_obj, env))

            for i in range(1, len(history)):
                # ABLATION: context is always zero — do NOT change this
                # to historical mean. This is the core No-Context intervention.
                slate_context = np.zeros(EMBEDDING_DIM)

                state_vec      = all_state_vecs[i]
                next_state_vec = all_state_vecs[i + 1]

                asin   = history.iloc[i]['itemId']
                action = item_id_to_idx.get(asin, 0)
                self.transitions.append((state_vec, action, slate_context, next_state_vec))

        print(f"Total yelp expert transitions (no-context): {len(self.transitions):,}")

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


# ═══════════════════════════════════════════════════════════════
# CANDIDATE POOL BUILDER  (identical to train_kronos_yelp.py)
# ═══════════════════════════════════════════════════════════════
def build_candidate_pool(user_id, user_history_ids, item_emb_dict, item_id_to_idx, device,
                         bpr_cache=None, sbert_cache=None):
    bpr_all     = (bpr_cache.get(user_id) or []) if bpr_cache else (get_precision_recommendations(user_id, n=120) or [])
    bpr_primary = bpr_all[:20]
    bpr_padding = bpr_all[20:]
    sbert_cands = (sbert_cache.get(user_id) or []) if sbert_cache else (get_discovery_recommendations(user_history_ids[-5:], n=20) or [])

    seen, pool_asins = set(), []
    for asin in bpr_primary + sbert_cands + bpr_padding:
        if asin not in seen and asin in item_id_to_idx:
            seen.add(asin)
            pool_asins.append(asin)
        if len(pool_asins) == NUM_CANDIDATES:
            break

    while len(pool_asins) < NUM_CANDIDATES and len(pool_asins) > 0:
        pool_asins.append(pool_asins[0])

    if len(pool_asins) == 0:
        pool_asins = list(item_id_to_idx.keys())[:NUM_CANDIDATES]

    pool_ids = [item_id_to_idx[asin] for asin in pool_asins]

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(
        np.stack([item_emb_dict.get(idx, zero_vec) for idx in pool_ids])
    ).unsqueeze(0).to(device)

    return pool_ids, embs


# ═══════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    device = torch.device(
        'cuda' if torch.cuda.is_available()  else
        'mps'  if torch.backends.mps.is_available() else
        'cpu'
    )
    print('--- KRONOS NO-CONTEXT YELP TRAINING (ABLATION) ---')
    print(f'Device          : {device}')
    print(f'Diversity λ     : {DIVERSITY_LAMBDA} (penalty always 0 due to zero context)')
    print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

    # ── Build ASIN <-> integer index mapping ─────────────────────────
    print("Building yelp item index mapping...")
    item_embeddings_raw = joblib.load('artifacts/yelp_item_embeddings.pkl')
    ITEM_IDS        = list(item_embeddings_raw.keys())
    ITEM_ID_TO_IDX  = {asin: idx for idx, asin in enumerate(ITEM_IDS)}
    yelp_INT_EMB_DICT = {
        idx: emb for idx, emb in enumerate(item_embeddings_raw.values())
    }
    print(f"Index mapping built: {len(ITEM_IDS):,} items.")

    env = YelpSlateRecSimEnvironment()

    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
    ).to(device)
    discriminator.movie_embeddings = yelp_INT_EMB_DICT

    # ── Expert dataset ────────────────────────────────────────────────
    slates_df       = pd.read_csv(EXPERT_SLATES_PATH)
    expert_user_ids = slates_df['userId'].unique()
    expert_dataset  = ExpertContextualDataset(
        env.train_df,
        expert_user_ids,
        env,
        item_embeddings=item_embeddings_raw,
        item_id_to_idx=ITEM_ID_TO_IDX,
    )
    expert_dataloader = DataLoader(
        expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    # ── Generator with BC warm start ──────────────────────────────────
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

    # Pre-cache BPR + SBERT
    from src.utils.candidate_generators_yelp import _load_bpr_components
    print("Pre-caching BPR recommendations for all users...")
    _bpr_model, _bpr_dataset = _load_bpr_components()
    _user_map, _, _item_map, _ = _bpr_dataset.mapping()
    _all_items_internal = list(_item_map.values())
    _reverse_item_map = {v: k for k, v in _item_map.items()}
    BPR_CACHE = {}
    for _uid in tqdm(env.train_df['userId'].unique(), desc="BPR cache"):
        if _uid in _user_map:
            _scores = _bpr_model.predict(_user_map[_uid], _all_items_internal)
            _top = np.argsort(-_scores)[:120]
            BPR_CACHE[_uid] = [_reverse_item_map[i] for i in _top]
        else:
            BPR_CACHE[_uid] = []
    print(f"BPR cache ready: {len(BPR_CACHE):,} users.")

    print("Pre-caching SBERT recommendations for all users...")
    SBERT_CACHE = {}
    for _uid in tqdm(env.train_df['userId'].unique(), desc="SBERT cache"):
        _user_hist = env.train_df[
            env.train_df['userId'] == _uid
        ].sort_values('timestamp').tail(5)['itemId'].tolist()
        SBERT_CACHE[_uid] = get_discovery_recommendations(_user_hist, n=20) or []
    print(f"SBERT cache ready: {len(SBERT_CACHE):,} users.")

    USER_HISTORY_CACHE = env.train_df.groupby('userId')['itemId'].apply(list).to_dict()
    print(f"User history cache ready: {len(USER_HISTORY_CACHE):,} users.")

    print('Starting yelp NO-CONTEXT training loop...')

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Kronos NoCtx Yelp'):

        # ═════════════════════════════════════════════════════════
        # PHASE 1 — TRAIN DISCRIMINATOR
        # ═════════════════════════════════════════════════════════
        disc_optimizer.zero_grad()

        try:
            expert_states, expert_actions, expert_contexts, expert_next_states = next(expert_iter)
        except StopIteration:
            expert_iter = iter(expert_dataloader)
            expert_states, expert_actions, expert_contexts, expert_next_states = next(expert_iter)

        expert_states      = expert_states.to(device)
        expert_actions     = expert_actions.to(device)
        # expert_contexts are already zero from ExpertContextualDataset
        expert_contexts    = expert_contexts.to(device)
        expert_next_states = expert_next_states.to(device)

        expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
        expert_logits, _ = discriminator(
            expert_states, expert_action_embs, expert_contexts,
            next_state=expert_next_states,
            log_pi=None,
        )

        policy_states, policy_actions, policy_contexts, policy_log_pis = [], [], [], []

        for _ in range(BATCH_SIZE):
            state_obj        = env.reset()
            user_state_vec   = state_to_vector(state_obj, env)
            user_history_ids = USER_HISTORY_CACHE.get(state_obj.user_id, [])

            pool_ids, cand_embs = build_candidate_pool(
                state_obj.user_id, user_history_ids,
                yelp_INT_EMB_DICT, ITEM_ID_TO_IDX, device,
                bpr_cache=BPR_CACHE, sbert_cache=SBERT_CACHE
            )

            with torch.no_grad():
                action_indices, log_probs_all = generator.choose_actions(
                    torch.FloatTensor(user_state_vec).unsqueeze(0).to(device),
                    cand_embs,
                    deterministic=False,
                )

            random_step    = np.random.randint(0, SLATE_SIZE)

            # ABLATION: always zero context (matches ExpertContextualDataset)
            context = np.zeros(EMBEDDING_DIM)

            action_id = pool_ids[action_indices[0, random_step].item()]
            log_pi    = log_probs_all[0, random_step].item()

            policy_states.append(user_state_vec)
            policy_actions.append(action_id)
            policy_contexts.append(context)
            policy_log_pis.append(log_pi)

        policy_states   = torch.FloatTensor(np.array(policy_states)).to(device)
        policy_actions  = torch.LongTensor(np.array(policy_actions)).to(device)
        policy_contexts = torch.FloatTensor(np.array(policy_contexts)).to(device)
        policy_log_pis  = torch.FloatTensor(np.array(policy_log_pis)).unsqueeze(1).to(device)

        policy_action_embs = discriminator.get_action_embedding(policy_actions, device)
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

        # ═════════════════════════════════════════════════════════
        # PHASE 2 — TRAIN GENERATOR
        # ═════════════════════════════════════════════════════════
        gen_optimizer.zero_grad()

        state_obj        = env.reset()
        user_state_vec   = state_to_vector(state_obj, env)
        user_history_ids = USER_HISTORY_CACHE.get(state_obj.user_id, [])

        pool_ids, cand_embs = build_candidate_pool(
            state_obj.user_id, user_history_ids,
            yelp_INT_EMB_DICT, ITEM_ID_TO_IDX, device,
            bpr_cache=BPR_CACHE, sbert_cache=SBERT_CACHE
        )

        user_state_tensor         = torch.FloatTensor(user_state_vec).unsqueeze(0).to(device)
        action_indices, log_probs = generator.choose_actions(
            user_state_tensor, cand_embs, deterministic=False
        )

        rewards = []

        with torch.no_grad():
            for i in range(SLATE_SIZE):

                action_idx_step = action_indices[:, i]
                action_emb = torch.gather(
                    cand_embs, 1,
                    action_idx_step.unsqueeze(-1).unsqueeze(-1).expand(
                        -1, -1, EMBEDDING_DIM
                    )
                ).squeeze(1)

                # ABLATION: always zero context → cos(0, x) = 0 → penalty = 0
                slate_context     = torch.zeros(1, EMBEDDING_DIM, device=device)
                diversity_penalty = torch.zeros(1, device=device)

                log_pi_step = log_probs[:, i:i+1].detach()

                # next_state=user_state_tensor matches train_kronos_yelp.py exactly.
                # Keeping s'=s ensures the shaping term h(s')-h(s)=0, identical to
                # full Kronos. Changing to None would introduce a second confound.
                _, raw_step_reward = discriminator(
                    user_state_tensor, action_emb, slate_context,
                    next_state=user_state_tensor,
                    log_pi=log_pi_step,
                )
                final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
                rewards.append(final_step_reward)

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

        # ── Checkpoint ────────────────────────────────────────────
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
                os.path.join(MODEL_SAVE_DIR, f'generator_kronos_nocontext_yelp_episode_{episode}.pth')
            )
            torch.save(
                discriminator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_nocontext_yelp_episode_{episode}.pth')
            )
            tqdm.write(f'  ✔ Checkpoints saved — episode {episode}')
