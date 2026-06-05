#!/usr/bin/env python3
"""
train_airl_pure_yelp.py
Pure AIRL (Lambda=0.0) on yelp CDs & Vinyl.
Identical to train_kronos_yelp.py but with zero diversity penalty.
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
    _load_bpr_components,
)
from train_composition_agent_yelp import state_to_vector

# â”€â”€ CONFIG â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
NUM_EPISODES        = 20000
SAVE_EVERY          = 1000
GEN_LEARNING_RATE   = 1e-4
DISC_LEARNING_RATE  = 1e-5
BATCH_SIZE          = 64
GAMMA               = 0.99
STATE_SIZE          = 389
EMBEDDING_DIM       = 384
HIDDEN_DIM          = 256
SLATE_SIZE          = 10
NUM_CANDIDATES      = 40
DIVERSITY_LAMBDA    = 0.0  # <--- PURE AIRL
MODEL_SAVE_DIR      = 'artifacts/models_airl_pure_yelp'
EXPERT_SLATES_PATH  = 'artifacts/yelp_expert_slates.csv'
PRETRAINED_BC_PATH  = 'artifacts/models_bc_yelp/bc_baseline_agent_yelp.pth'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ExpertContextualDataset(Dataset):
    def __init__(self, train_df, expert_user_ids, env, item_embeddings, item_id_to_idx):
        self.transitions = []
        for user_id in tqdm(expert_user_ids, desc='Experts'):
            history = train_df[train_df['userId'] == user_id].sort_values('timestamp')
            if len(history) < 2: continue
            all_state_vecs = []
            so = UserState(user_id=user_id)
            for k in range(len(history) + 1):
                prev = history.iloc[:k]
                so.rating_count = len(prev); so.avg_rating = float(prev['rating'].mean()) if len(prev)>0 else 0.0
                so.recent_history_ids = prev.tail(5)['itemId'].tolist(); all_state_vecs.append(state_to_vector(so, env))
            history_embs = []
            for i in range(1, len(history)):
                prev_id = history.iloc[i - 1]['itemId']
                if prev_id in item_embeddings: history_embs.append(item_embeddings[prev_id])
                context = np.mean(history_embs, axis=0) if history_embs else np.zeros(EMBEDDING_DIM)
                action = item_id_to_idx.get(history.iloc[i]['itemId'], 0)
                self.transitions.append((all_state_vecs[i], action, context, all_state_vecs[i+1]))
    def __len__(self): return len(self.transitions)
    def __getitem__(self, idx):
        s, a, c, sn = self.transitions[idx]
        return torch.FloatTensor(s), torch.tensor(a, dtype=torch.long), torch.FloatTensor(c), torch.FloatTensor(sn)

def build_candidate_pool(user_id, user_history_ids, item_emb_dict, item_id_to_idx, device, bpr_cache=None, sbert_cache=None):
    bpr_all = (bpr_cache.get(user_id) or []) if bpr_cache else []
    bpr_p, bpr_d = bpr_all[:20], bpr_all[20:]
    sbert_c = (sbert_cache.get(user_id) or []) if sbert_cache else []
    seen, pool = set(), []
    for mid in bpr_p + sbert_c + bpr_d:
        if mid not in seen and mid in item_id_to_idx:
            seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    pool_ids = [item_id_to_idx[m] for m in pool]
    zero = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embs = torch.FloatTensor(np.stack([item_emb_dict.get(idx, zero) for idx in pool_ids])).unsqueeze(0).to(device)
    return pool_ids, embs

if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    print('--- PURE AIRL yelp (LAMBDA=0.0) ---')
    item_embeddings_raw = joblib.load('artifacts/yelp_item_embeddings.pkl')
    ITEM_ID_TO_IDX = {asin: i for i, asin in enumerate(item_embeddings_raw.keys())}
    INT_EMB_DICT = {i: emb for i, emb in enumerate(item_embeddings_raw.values())}
    env = YelpSlateRecSimEnvironment()
    
    discriminator = AIRLDiscriminator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA).to(DEVICE)
    discriminator.movie_embeddings = INT_EMB_DICT
    
    expert_ids = pd.read_csv(EXPERT_SLATES_PATH)['userId'].unique()
    expert_loader = DataLoader(ExpertContextualDataset(env.train_df, expert_ids, env, item_embeddings_raw, ITEM_ID_TO_IDX), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    if os.path.exists(PRETRAINED_BC_PATH):
        generator.load_state_dict(torch.load(PRETRAINED_BC_PATH, map_location=DEVICE, weights_only=True))
        print(f'âœ“ BC loaded')
    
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

    gen_opt, disc_opt = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE), optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
    disc_crit, exp_iter, baseline = nn.BCEWithLogitsLoss(), iter(expert_loader), 0.0

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc='Pure AIRL yelp'):
        disc_opt.zero_grad()
        try: es, ea, ec, ens = next(exp_iter)
        except StopIteration: exp_iter = iter(expert_loader); es, ea, ec, ens = next(exp_iter)
        
        es, ea, ec, ens = es.to(DEVICE), ea.to(DEVICE), ec.to(DEVICE), ens.to(DEVICE)
        e_logits, _ = discriminator(es, discriminator.get_action_embedding(ea, DEVICE), ec, next_state=ens)
        
        st_obj = env.reset(); s_vec = state_to_vector(st_obj, env); u_hist = HISTORY_CACHE.get(st_obj.user_id, [])
        st_obj.avg_rating = float(AVG_RATING_CACHE.get(st_obj.user_id, 3.5))
        st_obj.rating_count = len(u_hist)
        st_obj.session_length = 0
        st_obj.recent_history_ids = u_hist[-5:]
        s_vec = state_to_vector(st_obj, env)
        p_ids, c_embs = build_candidate_pool(st_obj.user_id, u_hist, INT_EMB_DICT, ITEM_ID_TO_IDX, DEVICE, BPR_CACHE, SBERT_CACHE)
        
        with torch.no_grad(): indices, log_pi_all = generator.choose_actions(torch.FloatTensor(s_vec).unsqueeze(0).to(DEVICE), c_embs)
        
        r_step = np.random.randint(0, SLATE_SIZE); h_sofar = [INT_EMB_DICT[p_ids[indices[0, i].item()]] for i in range(r_step) if p_ids[indices[0, i].item()] in INT_EMB_DICT]
        p_ctx = np.mean(h_sofar, axis=0) if h_sofar else np.zeros(EMBEDDING_DIM)
        p_act = p_ids[indices[0, r_step].item()]
        
        p_logits, _ = discriminator(torch.FloatTensor(s_vec).unsqueeze(0).to(DEVICE), discriminator.get_action_embedding(torch.tensor([p_act]).to(DEVICE), DEVICE), torch.FloatTensor(p_ctx).unsqueeze(0).to(DEVICE), log_pi=log_pi_all[0, r_step].unsqueeze(0))
        d_loss = disc_crit(e_logits, torch.ones_like(e_logits)) + disc_crit(p_logits, torch.zeros_like(p_logits))
        d_loss.backward(); disc_opt.step()

        # Generator
        gen_opt.zero_grad()
        indices, log_probs = generator.choose_actions(torch.FloatTensor(s_vec).unsqueeze(0).to(DEVICE), c_embs)
        rews, h_gen = [], []
        with torch.no_grad():
            for i in range(SLATE_SIZE):
                aid = indices[:, i]; a_emb = torch.gather(c_embs, 1, aid.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, EMBEDDING_DIM)).squeeze(1)
                s_ctx = torch.mean(torch.stack(h_gen), dim=0).unsqueeze(0) if h_gen else torch.zeros(1, EMBEDDING_DIM).to(DEVICE)
                _, r_step_val = discriminator(torch.FloatTensor(s_vec).unsqueeze(0).to(DEVICE), a_emb, s_ctx, next_state=torch.FloatTensor(s_vec).unsqueeze(0).to(DEVICE), log_pi=log_probs[:, i:i+1])
                rews.append(r_step_val); h_gen.append(torch.from_numpy(INT_EMB_DICT[p_ids[aid.item()]]).float().to(DEVICE))
        
        rews = torch.cat(rews, dim=1); baseline = 0.99 * baseline + 0.01 * rews.mean().item()
        g_loss = -torch.mean(log_probs * (rews - baseline).detach())
        g_loss.backward(); gen_opt.step()

        if episode % SAVE_EVERY == 0:
            torch.save(generator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'airl_pure_episode_{episode}.pth'))

