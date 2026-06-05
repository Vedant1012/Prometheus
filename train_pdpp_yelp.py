#!/usr/bin/env python3
"""
train_pdpp_yelp.py — Train Positional DPP on Yelp.

Uses Yelp environment, ASIN <-> index mapping, and yelp embeddings.
"""

import os, sys, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import joblib

sys.path.insert(0, os.getcwd())

from src.imitation_learning.pdpp import PDPPModel, STATE_DIM, EMBEDDING_DIM, NUM_CANDIDATES
from src.environments.slate_env_yelp import YelpSlateRecSimEnvironment

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--epochs",     default=80,  type=int)
parser.add_argument("--batch_size", default=256, type=int)
parser.add_argument("--lr",         default=1e-3, type=float)
parser.add_argument("--hidden_dim", default=128, type=int)
parser.add_argument("--ckpt_dir",   default="artifacts/")
parser.add_argument("--seed",       default=42,  type=int)
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | Dataset: Yelp")

# ── Mapping & Data ────────────────────────────────────────────────────────────
print("Loading Yelp index mapping and embeddings...")
item_embeddings_raw = joblib.load('artifacts/yelp_item_embeddings.pkl')
ITEM_IDS        = list(item_embeddings_raw.keys())
ITEM_ID_TO_IDX  = {asin: idx for idx, asin in enumerate(ITEM_IDS)}
yelp_INT_EMB_DICT = {
    idx: emb for idx, emb in enumerate(item_embeddings_raw.values())
}

BC_DATA_PATH = "artifacts/bc_training_data_yelp_v1.pkl"
print(f"Loading BC training data from {BC_DATA_PATH}...")
with open(BC_DATA_PATH, "rb") as f:
    bc_data = pickle.load(f)

class PDPPYelpDataset(Dataset):
    def __init__(self, bc_data, item_emb_dict, item_id_to_idx):
        self.movie_ids = np.array(sorted(item_emb_dict.keys()), dtype=np.int32)
        self.embed_matrix = np.array(
            [item_emb_dict[mid] for mid in self.movie_ids],
            dtype=np.float32
        )
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}

        self.states      = []
        self.cand_ids    = []
        self.chosen_idxs = []

        skipped = 0
        for state_vec, candidate_ids, chosen_idx in bc_data:
            if not (0 <= chosen_idx < NUM_CANDIDATES):
                skipped += 1
                continue
            
            # Map candidate ASINs to int indices if they are strings
            if len(candidate_ids) > 0 and isinstance(candidate_ids[0], str):
                cands = [item_id_to_idx.get(cid, 0) for cid in candidate_ids[:NUM_CANDIDATES]]
            else:
                cands = candidate_ids[:NUM_CANDIDATES]

            self.states.append(state_vec.astype(np.float32))
            self.cand_ids.append(cands)
            self.chosen_idxs.append(chosen_idx)

        self.states = np.array(self.states, dtype=np.float32)

        print(f"  Valid samples: {len(self.chosen_idxs):,} | Skipped: {skipped:,}")
        print(f"  Dataset RAM:   states={self.states.nbytes/1e6:.0f}MB  "
              f"embeds={self.embed_matrix.nbytes/1e6:.0f}MB")

    def __len__(self):
        return len(self.chosen_idxs)

    def __getitem__(self, idx):
        cand_embeds = np.zeros((NUM_CANDIDATES, EMBEDDING_DIM), dtype=np.float32)
        for i, cid in enumerate(self.cand_ids[idx]):
            embed_idx = self.id_to_idx.get(cid, -1)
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

dataset    = PDPPYelpDataset(bc_data, yelp_INT_EMB_DICT, ITEM_ID_TO_IDX)
dataloader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate_fn,
                        num_workers=0)

model     = PDPPModel(hidden_dim=args.hidden_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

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

print(f"\nTraining PDPP Yelp for {args.epochs} epochs...")
best_loss = float('inf')

for epoch in range(1, args.epochs + 1):
    model.train()
    epoch_losses = []

    for states, cands, pos_idx in tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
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
        ckpt_path = os.path.join(args.ckpt_dir, "pdpp_yelp_best.pt")
        torch.save({
            'epoch':       epoch,
            'model_state': model.state_dict(),
            'loss':        best_loss,
            'args':        vars(args),
        }, ckpt_path)

final_path = os.path.join(args.ckpt_dir, "pdpp_yelp_final.pt")
torch.save({
    'epoch':       args.epochs,
    'model_state': model.state_dict(),
    'loss':        avg_loss,
    'args':        vars(args),
}, final_path)

print(f"\n✅ Yelp PDPP Training complete.")
print(f"   Best loss:  {best_loss:.4f}")
print(f"   Best ckpt:  {ckpt_path}")
