#!/usr/bin/env python3
"""
train_sasrec_yelp.py — Train SASRec on Yelp dataset.

Training approach:
  - Binary cross-entropy: for each position in the sequence,
    predict the next item vs. a random negative.
  - Sequences are truncated/padded to max_seq_len from the left.

Output: artifacts/models_sasrec_yelp/sasrec_yelp.pth
        artifacts/sasrec_yelp_item_map.pkl
"""

import os, sys, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import joblib

sys.path.insert(0, os.getcwd())
from src.baselines.sasrec import SASRec

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
TRAIN_PATH = "data/processed/yelp_train_df.csv"
TEST_PATH  = "data/processed/yelp_test_df.csv"
SAVE_DIR   = "artifacts/models_sasrec_yelp"
MODEL_PATH = os.path.join(SAVE_DIR, "sasrec_yelp.pth")
MAP_PATH   = os.path.join(SAVE_DIR, "sasrec_yelp_item_map.pkl")

MAX_SEQ_LEN = 50
HIDDEN_DIM  = 128
NUM_HEADS   = 2
NUM_BLOCKS  = 2
DROPOUT     = 0.2
EPOCHS      = 50
BATCH_SIZE  = 256
LR          = 1e-4
SEED        = 42

# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════
class SASRecDataset(Dataset):
    """
    Each sample: (input_seq, pos_item, neg_item)
    - input_seq: left-padded sequence of item indices [0..max_seq_len-1]
    - pos_item:  the next item (ground truth)
    - neg_item:  a random negative item
    """
    def __init__(self, user_sequences, num_items, max_seq_len):
        self.samples = []
        self.num_items = num_items
        self.max_seq_len = max_seq_len

        for uid, seq in user_sequences.items():
            if len(seq) < 2:
                continue
            # Each position after the first is a training example
            for t in range(1, len(seq)):
                input_ids = seq[max(0, t - max_seq_len):t]
                pos_item = seq[t]
                self.samples.append((input_ids, pos_item))

        print(f"  SASRec training samples: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_ids, pos_item = self.samples[idx]

        # Left-pad to max_seq_len
        padded = [0] * (self.max_seq_len - len(input_ids)) + input_ids
        padded = padded[-self.max_seq_len:]  # Truncate if needed

        # Random negative (not in the input or positive)
        neg_item = random.randint(1, self.num_items)
        while neg_item == pos_item or neg_item in input_ids:
            neg_item = random.randint(1, self.num_items)

        return (
            torch.LongTensor(padded),
            torch.tensor(pos_item, dtype=torch.long),
            torch.tensor(neg_item, dtype=torch.long),
        )


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)
    all_items = pd.concat([train_df, test_df])["itemId"].unique().tolist()

    # Build item ID mapping (1-indexed, 0 = padding)
    item_to_idx = {item: i + 1 for i, item in enumerate(all_items)}
    idx_to_item = {v: k for k, v in item_to_idx.items()}
    num_items = len(item_to_idx)
    print(f"Items: {num_items:,}")

    # Build user sequences (chronologically sorted)
    user_seqs = {}
    for uid, group in train_df.sort_values("timestamp").groupby("userId"):
        seq = [item_to_idx[iid] for iid in group["itemId"].tolist() if iid in item_to_idx]
        if len(seq) >= 2:
            user_seqs[uid] = seq

    print(f"Users with sequences: {len(user_seqs):,}")

    dataset = SASRecDataset(user_seqs, num_items, MAX_SEQ_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=(device.type == "cuda"))

    model = SASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        num_blocks=NUM_BLOCKS,
        dropout=DROPOUT,
    ).to(device)

    # Scale down initial embeddings to prevent logit explosion
    with torch.no_grad():
        model.item_emb.weight.data.normal_(0, 0.01)
        model.pos_emb.weight.data.normal_(0, 0.01)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.1)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {EPOCHS} epochs...")

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_samples = 0.0, 0

        for input_ids, pos_ids, neg_ids in tqdm(loader, desc=f"Epoch {epoch:02d}", leave=False):
            input_ids = input_ids.to(device)
            pos_ids   = pos_ids.to(device)
            neg_ids   = neg_ids.to(device)

            # Get hidden representation at last position
            log_feats = model(input_ids)          # (B, S, D)
            final_feat = log_feats[:, -1, :]      # (B, D)

            # Positive and negative scores
            pos_embs = model.item_emb(pos_ids)    # (B, D)
            neg_embs = model.item_emb(neg_ids)    # (B, D)

            pos_logits = (final_feat * pos_embs).sum(dim=-1)  # (B,)
            neg_logits = (final_feat * neg_embs).sum(dim=-1)  # (B,)

            # Numerically stable BPR loss using F.logsigmoid
            loss = -torch.nn.functional.logsigmoid(pos_logits - neg_logits).mean()

            # L2 regularization on embeddings (stable computation)
            l2_reg = 1e-6 * ((pos_embs ** 2).sum() + (neg_embs ** 2).sum()) / pos_embs.size(0)
            loss = loss + l2_reg

            if torch.isnan(loss):
                print(f"\\n  [DEBUG] NaN detected in epoch {epoch}!")
                print(f"  [DEBUG] pos_logits NaN: {torch.isnan(pos_logits).any().item()}")
                print(f"  [DEBUG] neg_logits NaN: {torch.isnan(neg_logits).any().item()}")
                print(f"  [DEBUG] final_feat NaN: {torch.isnan(final_feat).any().item()}")
                print(f"  [DEBUG] pos_embs NaN: {torch.isnan(pos_embs).any().item()}")
                with torch.no_grad():
                    emb_norm = model.item_emb.weight.norm(dim=-1).max().item()
                    print(f"  [DEBUG] Max embedding norm: {emb_norm:.2f}")
                sys.exit(1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)

        scheduler.step()

        if total_samples == 0:
            print(f"  Epoch {epoch:02d}/{EPOCHS}  FAILED (All batches skipped)")
            continue

        avg_loss = total_loss / total_samples

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d}/{EPOCHS}  loss={avg_loss:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    # Save final model
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    # Save mapping
    os.makedirs(SAVE_DIR, exist_ok=True)
    joblib.dump({"item_to_idx": item_to_idx, "idx_to_item": idx_to_item,
                 "num_items": num_items}, MAP_PATH)

    print(f"\n✅ SASRec trained. Best loss: {best_loss:.4f}")
    print(f"   Model: {MODEL_PATH}")
    print(f"   Mapping: {MAP_PATH}")


if __name__ == "__main__":
    train()
