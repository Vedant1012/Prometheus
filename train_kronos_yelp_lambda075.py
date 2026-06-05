#!/usr/bin/env python3
"""
train_kronos_yelp.py
KRONOS on yelp CDs & Vinyl â€” adapted from train_kronos.py.

Changes vs train_kronos.py:
  1.  YelpSlateRecSimEnvironment and candidate_generators_yelp imports
  2.  yelp artifact paths (embeddings, BPR model, expert slates, BC weights)
  3.  itemId column throughout (yelp uses ASIN strings, not integer movieIds)
  4.  ASIN -> int index mapping built at startup so LongTensor ops are unchanged
  5.  discriminator.movie_embeddings patched to integer-indexed yelp embeddings
  6.  ExpertContextualDataset receives item_embeddings (ASIN-keyed) + item_id_to_idx separately
  7.  build_candidate_pool converts ASIN candidates -> integer indices for pool_ids
  All training logic, AIRL objective, REINFORCE, diversity penalty: UNCHANGED.

  One-line prerequisite â€” add to YelpSlateRecSimEnvironment.__init__:
      self.movie_embeddings = self.item_embeddings
  This lets state_to_vector (from train_composition_agent) work with no changes.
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


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CONFIGURATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

MODEL_SAVE_DIR            = 'artifacts/models_kronos_yelp_lambda075'
EXPERT_SLATES_PATH        = 'artifacts/yelp_expert_slates.csv'
# Pretrained agent needs to exist for warm start
PRETRAINED_GENERATOR_PATH = 'artifacts/models_bc_yelp/bc_baseline_agent_yelp.pth'

DIVERSITY_LAMBDA = 0.75
GRAD_CLIP_NORM   = 1.0


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# EXPERT DATASET  (yelp version)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
class ExpertContextualDataset(Dataset):
    """
    Builds (state, action, context, next_state) transitions from yelp expert histories.

    Two embedding dicts are kept separate:
      item_embeddings  â€” ASIN-keyed  â€” used for history/context lookups (strings)
      item_id_to_idx   â€” ASIN -> int â€” converts actions to LongTensor-compatible indices

    next_state definition: same episode-level approximation as train_kronos.py.
    """
    def __init__(self, train_df, expert_user_ids, env, item_embeddings, item_id_to_idx):
        self.transitions = []
        print("Processing yelp expert histories into (s, a, context, s') transitions...")

        for user_id in tqdm(expert_user_ids, desc='Processing experts'):
            history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
            if len(history) < 2:
                continue

            # â”€â”€ Pass 1: pre-compute all state vectors for this user â”€â”€â”€â”€â”€â”€â”€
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

            # â”€â”€ Pass 2: build transitions with next_state â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            history_embs = []
            for i in range(1, len(history)):
                prev_item_id = history.iloc[i - 1]['itemId']
                if prev_item_id in item_embeddings:
                    history_embs.append(item_embeddings[prev_item_id])

                slate_context = (
                    np.mean(history_embs, axis=0)
                    if history_embs
                    else np.zeros(EMBEDDING_DIM)
                )

                state_vec      = all_state_vecs[i]
                next_state_vec = all_state_vecs[i + 1]

                # Convert ASIN to integer index for LongTensor compatibility
                asin   = history.iloc[i]['itemId']
                action = item_id_to_idx.get(asin, 0)
                self.transitions.append((state_vec, action, slate_context, next_state_vec))

        print(f"Total yelp expert transitions: {len(self.transitions):,}")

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


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CANDIDATE POOL BUILDER  (yelp version)
# pool_ids are integer indices so discriminator.movie_embeddings lookups are int-keyed.
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

    # Convert ASINs to integer indices â€” consistent with discriminator.movie_embeddings
    pool_ids = [item_id_to_idx[asin] for asin in pool_asins]

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(
        np.stack([item_emb_dict.get(idx, zero_vec) for idx in pool_ids])
    ).unsqueeze(0).to(device)

    return pool_ids, embs


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN TRAINING LOOP
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    device = torch.device(
        'cuda' if torch.cuda.is_available()  else
        'mps'  if torch.backends.mps.is_available() else
        'cpu'
    )
    print('--- KRONOS yelp TRAINING INITIATED (TRUE AIRL) ---')
    print(f'Device          : {device}')
    print(f'Diversity Î»     : {DIVERSITY_LAMBDA}')
    print(f'BC warm start   : {PRETRAINED_GENERATOR_PATH}')

    # â”€â”€ Build ASIN <-> integer index mapping â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Required because discriminator uses LongTensor (int) ops on item IDs.
    # item_embeddings_raw : {asin: np.array}  (ASIN-keyed, for state_to_vector / context)
    # yelp_INT_EMB_DICT : {int:  np.array}  (int-keyed,  for discriminator / pool lookup)
    print("Building yelp item index mapping...")
    item_embeddings_raw = joblib.load('artifacts/yelp_item_embeddings.pkl')
    ITEM_IDS        = list(item_embeddings_raw.keys())              # idx -> ASIN
    ITEM_ID_TO_IDX  = {asin: idx for idx, asin in enumerate(ITEM_IDS)}  # ASIN -> idx
    yelp_INT_EMB_DICT = {
        idx: emb for idx, emb in enumerate(item_embeddings_raw.values())
    }
    print(f"Index mapping built: {len(ITEM_IDS):,} items.")

    env = YelpSlateRecSimEnvironment()

    discriminator = AIRLDiscriminator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA
    ).to(device)

    # Patch discriminator to use integer-indexed yelp embeddings.
    # get_action_embedding(LongTensor) will now look up int -> np.array correctly.
    discriminator.movie_embeddings = yelp_INT_EMB_DICT

    # â”€â”€ Expert dataset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    slates_df       = pd.read_csv(EXPERT_SLATES_PATH)
    expert_user_ids = slates_df['userId'].unique()
    expert_dataset  = ExpertContextualDataset(
        env.train_df,
        expert_user_ids,
        env,
        item_embeddings=item_embeddings_raw,   # ASIN-keyed for context/history lookups
        item_id_to_idx=ITEM_ID_TO_IDX,         # ASIN -> int for action tensor
    )
    expert_dataloader = DataLoader(
        expert_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    # â”€â”€ Generator with BC warm start â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
        print(f'âœ… BC warm start loaded from {PRETRAINED_GENERATOR_PATH}')
    else:
        print('âš ï¸  BC weights not found â€” training from scratch.')

    gen_optimizer  = optim.Adam(generator.parameters(),     lr=GEN_LEARNING_RATE)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
    disc_criterion = nn.BCEWithLogitsLoss()

    reward_baseline   = 0.0
    baseline_momentum = 0.99

    expert_iter = iter(expert_dataloader)

    # Pre-cache BPR top-120 for all training users â€” eliminates 65 BPR calls/episode
    from src.utils.candidate_generators_yelp import _load_bpr_components
    print("Pre-caching BPR recommendations for all users (one-time cost)...")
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

    # Pre-cache SBERT top-20 for all users â€” each user's last-5 history is fixed
    print("Pre-caching SBERT recommendations for all users (one-time cost)...")
    SBERT_CACHE = {}
    for _uid in tqdm(env.train_df['userId'].unique(), desc="SBERT cache"):
        _user_hist = env.train_df[
            env.train_df['userId'] == _uid
        ].sort_values('timestamp').tail(5)['itemId'].tolist()
        SBERT_CACHE[_uid] = get_discovery_recommendations(_user_hist, n=20) or []
    print(f"SBERT cache ready: {len(SBERT_CACHE):,} users.")

    USER_HISTORY_CACHE = env.train_df.groupby('userId')['itemId'].apply(list).to_dict()
    print(f"User history cache ready: {len(USER_HISTORY_CACHE):,} users.")

    print('Starting yelp training loop...')

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Kronos yelp Episodes'):

        # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
        # PHASE 1 â€” TRAIN DISCRIMINATOR
        # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
        disc_optimizer.zero_grad()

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
            history_so_far = []
            for i in range(random_step):
                item_idx = pool_ids[action_indices[0, i].item()]
                if item_idx in yelp_INT_EMB_DICT:
                    history_so_far.append(yelp_INT_EMB_DICT[item_idx])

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

        # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
        # PHASE 2 â€” TRAIN GENERATOR
        # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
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

                log_pi_step = log_probs[:, i:i+1].detach()

                _, raw_step_reward = discriminator(
                    user_state_tensor, action_emb, slate_context,
                    next_state=user_state_tensor,
                    log_pi=log_pi_step,
                )
                final_step_reward = raw_step_reward - diversity_penalty.unsqueeze(1)
                rewards.append(final_step_reward)

                item_idx = pool_ids[action_idx_step.item()]
                if item_idx in yelp_INT_EMB_DICT:
                    history_so_far_embs_gen.append(
                        torch.from_numpy(
                            yelp_INT_EMB_DICT[item_idx]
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

        # â”€â”€ Checkpoint â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
                os.path.join(MODEL_SAVE_DIR, f'generator_kronos_yelp_episode_{episode}.pth')
            )
            torch.save(
                discriminator.state_dict(),
                os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_yelp_episode_{episode}.pth')
            )
            tqdm.write(f'  âœ“ Checkpoints saved â€” episode {episode}')

