#!/usr/bin/env python3
"""
train_pdpp_ml1m.py — Train Positional DPP on MovieLens 1M.

The ML-1M BC cache stores (state_vec, chosen_idx) — no candidate pool.
This script rebuilds candidate pools from the raw training data using
the same BPR+SBERT pool construction as all other ML-1M models, then
trains the PDPP kernel on the DPP log-likelihood objective.

Output: artifacts/pdpp_ml1m_best.pt
"""

import os, sys, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import joblib
import pandas as pd

sys.path.insert(0, os.getcwd())

from src.imitation_learning.pdpp import PDPPModel, STATE_DIM, EMBEDDING_DIM, NUM_CANDIDATES
from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# ── Configuration ─────────────────────────────────────────────────────────────
EPOCHS      = 80
BATCH_SIZE  = 256
LR          = 1e-3
HIDDEN_DIM  = 128
SEED        = 42
CKPT_DIR    = "artifacts"

HISTORY_WINDOW   = 5
STATE_SIZE       = 389
NUM_BPR          = 20
NUM_SBERT        = 20
BPR_FETCH_SIZE   = 120

# Expert thresholds (same as pretrain_bc_kronos_ml1m.py)
RATING_COUNT_THRESHOLD = 50
AVG_RATING_THRESHOLD   = 3.5

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | Dataset: ML-1M")


# ── State vector (matches pretrain_bc_kronos_ml1m.py layout) ──────────────────
def build_state_vector(rating_count, avg_rating, recent_history_ids, movie_embeddings):
    scalars = np.array(
        [float(rating_count), float(avg_rating), 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    recent = recent_history_ids[-HISTORY_WINDOW:]
    embs = [movie_embeddings[mid] for mid in recent if mid in movie_embeddings]
    history_vec = (
        np.mean(embs, axis=0).astype(np.float32)
        if embs
        else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    )
    return np.concatenate([scalars, history_vec])


# ── Candidate pool (same as pretrain_bc_kronos_ml1m.py — honest, no force-include) ──
def build_candidate_pool(user_id, history_ids, target_movie_id):
    """Returns (pool, label_idx) or raises KeyError if target not in pool."""
    bpr_all     = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
    bpr_primary = bpr_all[:NUM_BPR]
    bpr_padding = bpr_all[NUM_BPR:]
    sbert_cands = get_discovery_recommendations(history_ids[-5:], n=NUM_SBERT) or []

    seen, pool = set(), []
    for mid in bpr_primary + sbert_cands:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break

    if len(pool) < NUM_CANDIDATES:
        for mid in bpr_padding:
            if mid not in seen:
                seen.add(mid)
                pool.append(mid)
            if len(pool) == NUM_CANDIDATES:
                break

    if target_movie_id not in pool:
        raise KeyError('target_not_in_pool')

    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(random.choice(pool))

    label_idx = pool.index(target_movie_id)
    return pool, label_idx


# ── Dataset ───────────────────────────────────────────────────────────────────
class PDPPDatasetML1M(Dataset):
    """
    Builds PDPP training triples: (state, candidate_embeddings, chosen_idx).
    Candidate pools are built from BPR+SBERT (honest — no force-include).
    """
    def __init__(self, train_df, movie_embeddings):
        self.embed_matrix_dict = movie_embeddings  # {movie_id: np.array(384)}

        # Build sorted lookup for embedding matrix
        self.movie_ids = np.array(sorted(movie_embeddings.keys()), dtype=np.int32)
        self.embed_matrix = np.array(
            [movie_embeddings[mid] for mid in self.movie_ids],
            dtype=np.float32
        )
        self.id_to_embed_idx = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Find expert users
        user_stats = train_df.groupby('userId').agg(
            rating_count=('rating', 'size'),
            avg_rating=('rating', 'mean'),
        )
        expert_ids = set(
            user_stats[
                (user_stats['rating_count'] >= RATING_COUNT_THRESHOLD) &
                (user_stats['avg_rating']   >= AVG_RATING_THRESHOLD)
            ].index
        )
        print(f"  Expert users: {len(expert_ids)}")

        expert_df = train_df[train_df['userId'].isin(expert_ids)]

        self.states      = []
        self.cand_pools  = []  # list of list[40 int movie_ids]
        self.chosen_idxs = []

        skipped = 0
        total   = 0

        for user_id, group in tqdm(expert_df.groupby('userId'),
                                   desc="Building PDPP triples", total=len(expert_ids)):
            history   = group.sort_values('timestamp')
            movie_ids = history['movieId'].tolist()

            user_total_count = int(user_stats.loc[user_id, 'rating_count'])
            user_avg_rating  = float(user_stats.loc[user_id, 'avg_rating'])

            for t in range(1, len(movie_ids)):
                total += 1
                context_ids = movie_ids[:t]
                target_id   = movie_ids[t]

                try:
                    pool, label_idx = build_candidate_pool(
                        user_id, context_ids, target_id
                    )
                except KeyError:
                    skipped += 1
                    continue

                state_vec = build_state_vector(
                    user_total_count, user_avg_rating,
                    context_ids, movie_embeddings
                )

                self.states.append(state_vec)
                self.cand_pools.append(pool)
                self.chosen_idxs.append(label_idx)

        self.states = np.array(self.states, dtype=np.float32)
        coverage = len(self.chosen_idxs) / max(total, 1) * 100

        print(f"  Valid triples: {len(self.chosen_idxs):,} | "
              f"Skipped: {skipped:,} | Coverage: {coverage:.1f}%")
        print(f"  Dataset RAM: states={self.states.nbytes/1e6:.0f}MB  "
              f"embeds={self.embed_matrix.nbytes/1e6:.0f}MB")

    def __len__(self):
        return len(self.chosen_idxs)

    def __getitem__(self, idx):
        cand_embeds = np.zeros((NUM_CANDIDATES, EMBEDDING_DIM), dtype=np.float32)
        for i, mid in enumerate(self.cand_pools[idx]):
            embed_idx = self.id_to_embed_idx.get(mid, -1)
            if embed_idx >= 0:
                cand_embeds[i] = self.embed_matrix[embed_idx]

        return {
            'state':   torch.from_numpy(self.states[idx]),
            'cands':   torch.from_numpy(cand_embeds),
            'pos_idx': [self.chosen_idxs[idx]],
        }


def collate_fn(batch):
    states  = torch.stack([b['state'] for b in batch])
    cands   = torch.stack([b['cands'] for b in batch])
    pos_idx = [b['pos_idx'] for b in batch]
    return states, cands, pos_idx


# ── DPP log-likelihood (identical to train_pdpp_yelp.py) ──────────────────────
def dpp_log_likelihood(L_batch, pos_indices_batch):
    B = L_batch.shape[0]
    Y = torch.tensor([idx[0] for idx in pos_indices_batch], dtype=torch.long, device=L_batch.device)
    batch_idx = torch.arange(B, device=L_batch.device)
    L_Y_val   = L_batch[batch_idx, Y, Y]
    logdet_LY = torch.log(L_Y_val + 1e-8)

    eps_L = 1e-5 * torch.eye(L_batch.shape[-1], device=L_batch.device)
    L_I = L_batch + eps_L

    try:
        chol_LI = torch.linalg.cholesky(L_I.cpu()).to(L_I.device)
    except torch.linalg.LinAlgError:
        svd_vals = torch.linalg.svdvals(L_I.cpu()).to(L_I.device)
        logdet_LI = torch.log(svd_vals + 1e-8).sum(-1)
        sample_losses = -(logdet_LY - logdet_LI)
        return sample_losses.mean()

    diagonals = torch.diagonal(chol_LI, dim1=-2, dim2=-1)
    logdet_LI = 2.0 * diagonals.log().sum(-1)
    sample_losses = -(logdet_LY - logdet_LI)
    return sample_losses.mean()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading ML-1M environment for embeddings...")
    env = SlateRecSimEnvironmentML1M()
    movie_embeddings = env.movie_embeddings
    train_df = env.train_df
    print(f"  Movies: {len(movie_embeddings):,} | Train rows: {len(train_df):,}")

    print("\nBuilding PDPP training dataset (this builds BPR+SBERT pools per transition)...")
    dataset = PDPPDatasetML1M(train_df, movie_embeddings)

    del env
    import gc; gc.collect()
    print("Environment freed from memory")

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE,
                            shuffle=True, collate_fn=collate_fn,
                            num_workers=0)

    model     = PDPPModel(hidden_dim=HIDDEN_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

    print(f"\nTraining PDPP ML-1M for {EPOCHS} epochs...")
    best_loss = float('inf')
    ckpt_path = os.path.join(CKPT_DIR, "pdpp_ml1m_best.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_losses = []

        for states, cands, pos_idx in tqdm(dataloader,
                                           desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
            states = states.to(device)
            cands  = cands.to(device)

            L, _ = model.compute_L_kernel(states, cands)
            loss = dpp_log_likelihood(L, pos_idx)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())

        scheduler.step()

        avg_loss = np.mean(epoch_losses)
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'loss':        best_loss,
            }, ckpt_path)

    final_path = os.path.join(CKPT_DIR, "pdpp_ml1m_final.pt")
    torch.save({
        'epoch':       EPOCHS,
        'model_state': model.state_dict(),
        'loss':        avg_loss,
    }, final_path)

    print(f"\n✅ ML-1M PDPP Training complete.")
    print(f"   Best loss:  {best_loss:.4f}")
    print(f"   Best ckpt:  {ckpt_path}")
