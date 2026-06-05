#!/usr/bin/env python3
# pretrain_bc_kronos_ml1m.py
# Behavioral Cloning pretraining for Kronos --- MovieLens-1M.
# HONEST VERSION: No force-include. Only trains on realizable steps
# where target naturally appears in BPR+SBERT candidate pool.
# Methodology identical to pretrain_bc_kronos25m.py for cross-dataset consistency.

import os
import sys
import random
import pickle
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
import joblib
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# --- CONFIGURATION ---
ARTIFACTS_PATH  = Path('artifacts')
DATA_PATH       = Path('data_ml1m/processed')
TRAIN_FILE      = DATA_PATH       / 'train_df.csv'
CACHE_FILE      = ARTIFACTS_PATH  / 'bc_training_data_ml1m.pkl'
CHECKPOINT_DIR  = ARTIFACTS_PATH  / 'models_act2'
CHECKPOINT_PATH = CHECKPOINT_DIR  / 'bc_baseline_agent_ml1m.pth'
EMBEDDINGS_FILE = ARTIFACTS_PATH  / 'ml1m_movie_embeddings.pkl'  # ML-1M embeddings

# Expert user thresholds (ML-1M has ~6k users; lower than 25M's 500)
RATING_COUNT_THRESHOLD = 50
AVG_RATING_THRESHOLD   = 3.5   # lowered from 4.0 — ML-1M has fewer users

NUM_BPR          = 20
NUM_SBERT        = 20
NUM_CANDIDATES   = NUM_BPR + NUM_SBERT   # 40
BPR_FETCH_SIZE   = NUM_CANDIDATES * 3    # 120 — one call, slice for padding
HISTORY_WINDOW   = 5

STATE_SIZE     = 389   # 5 scalars + 384-dim SBERT history embedding
EMBEDDING_DIM  = 384
HIDDEN_DIM     = 256

EPOCHS      = 15
BATCH_SIZE  = 512
LR          = 1e-3
SEED        = 42
NUM_WORKERS = 0   # WSL/Windows safe

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)-8s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(ARTIFACTS_PATH / 'bc_pretrain_ml1m.log'), mode='w'),
    ],
)
log = logging.getLogger(__name__)


# --- STATE VECTOR (389-dim) ---
# Layout identical to pretrain_bc_kronos25m.py for cross-dataset consistency:
#   [0] rating_count  — total training ratings (raw, unnormalized)
#   [1] avg_rating    — mean rating over training history
#   [2] session_length — 0.0 for BC pretraining
#   [3] time_since_last — 0.0 unused
#   [4] genre_diversity — 0.0 unused
#   [5:389] mean SBERT embedding over last-5 history items (384-dim)
# NOTE: raw scalar scale intentionally matches 25M BC methodology.
# state_to_vector (used in Kronos/AIRL/eval) normalizes differently;
# this mismatch is consistent across 25M and ML-1M and documented.
def build_state_vector(
    rating_count: int,
    avg_rating: float,
    recent_history_ids: list,
    movie_embeddings: dict,
) -> np.ndarray:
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
    state_vec = np.concatenate([scalars, history_vec])
    assert state_vec.shape[0] == STATE_SIZE, (
        f"State dim mismatch: got {state_vec.shape[0]}, expected {STATE_SIZE}"
    )
    return state_vec


# --- CANDIDATE POOL BUILDER (HONEST — no force-include) ---
def build_candidate_pool(
    user_id: int,
    history_ids: list,
    target_movie_id: int,
) -> tuple:
    """
    Returns (pool, label_idx).
    Raises KeyError('target_not_in_pool') if target not in natural pool.
    """
    bpr_all     = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
    bpr_primary = bpr_all[:NUM_BPR]
    bpr_padding = bpr_all[NUM_BPR:]
    sbert_cands = get_discovery_recommendations(history_ids[-5:], n=NUM_SBERT) or []

    seen = set()
    pool = []
    for mid in bpr_primary + sbert_cands:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break

    # Pad using BPR tail if primary pool is short
    if len(pool) < NUM_CANDIDATES:
        for mid in bpr_padding:
            if mid not in seen:
                seen.add(mid)
                pool.append(mid)
            if len(pool) == NUM_CANDIDATES:
                break

    # HONEST: skip if target not in natural pool
    if target_movie_id not in pool:
        raise KeyError('target_not_in_pool')

    # Corner case: pad by duplication (rarely triggered)
    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(random.choice(pool))

    label_idx = pool.index(target_movie_id)
    return pool, label_idx


# --- PHASE 1: OFFLINE PREPROCESSING ---
def preprocess_and_cache(
    train_df: pd.DataFrame,
    movie_embeddings: dict,
) -> list:
    log.info("Phase 1 — building BC training triples from expert users (HONEST ML-1M)...")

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
    log.info(f"Expert users: {len(expert_ids)}")
    if len(expert_ids) < 50:
        log.warning(
            f"Only {len(expert_ids)} expert users found. "
            "Consider lowering RATING_COUNT_THRESHOLD or AVG_RATING_THRESHOLD."
        )

    expert_df = train_df[train_df['userId'].isin(expert_ids)]
    triples   = []
    skipped   = 0

    for user_id, group in tqdm(
        expert_df.groupby('userId'),
        desc="Building triples",
        total=len(expert_ids),
    ):
        history   = group.sort_values('timestamp')
        movie_ids = history['movieId'].tolist()

        user_total_count = int(user_stats.loc[user_id, 'rating_count'])
        user_avg_rating  = float(user_stats.loc[user_id, 'avg_rating'])

        for t in range(1, len(movie_ids)):
            context_ids = movie_ids[:t]
            target_id   = movie_ids[t]

            state_vec = build_state_vector(
                rating_count=user_total_count,
                avg_rating=user_avg_rating,
                recent_history_ids=context_ids,
                movie_embeddings=movie_embeddings,
            )

            try:
                _, label_idx = build_candidate_pool(user_id, context_ids, target_id)
                triples.append((state_vec, label_idx))
            except KeyError:
                skipped += 1
            except Exception as exc:
                log.debug(f"Skip user={user_id} t={t}: {exc}")
                skipped += 1

    coverage_rate = len(triples) / max(len(triples) + skipped, 1) * 100
    log.info(
        f"Triples: {len(triples):,} | "
        f"Skipped (target not in pool): {skipped:,} | "
        f"Natural coverage: {coverage_rate:.1f}%"
    )
    if len(triples) < 500:
        log.warning(
            f"Very few training examples ({len(triples)}). "
            "BC may underfit. Lower AVG_RATING_THRESHOLD or RATING_COUNT_THRESHOLD."
        )

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(triples, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"Cache saved: {CACHE_FILE}")

    return triples


# --- DATASET ---
class BCDataset(Dataset):
    def __init__(self, triples: list):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        state_vec, label_idx = self.triples[idx]
        return (
            torch.tensor(state_vec,  dtype=torch.float32),
            torch.tensor(label_idx,  dtype=torch.long),
        )


# --- PHASE 2: GPU TRAINING ---
def train_bc(triples: list, device: torch.device) -> None:
    log.info("Phase 2 — GPU training (HONEST BC ML-1M)...")

    dataset = BCDataset(triples)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == 'cuda'),
    )

    model = SlateGenerator(
        state_size=STATE_SIZE,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_candidates=NUM_CANDIDATES,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.1)
    criterion = nn.CrossEntropyLoss()

    log.info(f"Params: {sum(p.numel() for p in model.parameters()):,} | "
             f"Batches/epoch: {len(loader)}")

    best_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        correct    = 0
        total      = 0

        for state_vec, label_idx in loader:
            state_vec = state_vec.to(device)   # (B, 389)
            label_idx = label_idx.to(device)   # (B,)
            B = state_vec.size(0)

            h = torch.zeros(B, HIDDEN_DIM,   device=device)
            c = torch.zeros(B, HIDDEN_DIM,   device=device)
            prev_item_emb = torch.zeros(B, EMBEDDING_DIM, device=device)

            # Single forward pass — step 0 of LSTM (fresh hidden state)
            action_logits, _ = model(state_vec, prev_item_emb, (h, c))  # (B, 40)
            loss = criterion(action_logits, label_idx)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item() * B
            correct    += (action_logits.argmax(dim=-1) == label_idx).sum().item()
            total      += B

        scheduler.step()
        avg_loss = epoch_loss / total
        acc      = (correct / total) * 100.0

        log.info(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss: {avg_loss:.4f} | "
            f"top1_acc: {acc:.2f}% | "
            f"lr: {scheduler.get_last_lr()[0]:.2e}"
        )

        # Sanity check: epoch-1 accuracy should not be suspiciously high
        if epoch == 1 and acc > 50.0:
            log.warning(
                f"Epoch 1 accuracy {acc:.1f}% is suspiciously high. "
                "Check for data leakage or stale cache."
            )

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            log.info(f"  ✓ Best model → {CHECKPOINT_PATH}")

        # Epoch-interval checkpoint every 5 epochs (crash recovery)
        if epoch % 5 == 0:
            interval_path = CHECKPOINT_DIR / f'bc_ml1m_epoch{epoch:02d}.pth'
            torch.save(model.state_dict(), interval_path)
            log.info(f"  ✓ Interval checkpoint → {interval_path}")

    log.info(f"Training complete. Best loss: {best_loss:.4f}")
    log.info(f"BC checkpoint ready: {CHECKPOINT_PATH}")


# --- MAIN ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--skip-phase1',
        action='store_true',
        help='Load existing cache instead of rebuilding (saves ~30 min).',
    )
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Device: {device}")

    train_df         = pd.read_csv(TRAIN_FILE)
    movie_embeddings = joblib.load(EMBEDDINGS_FILE)
    log.info(
        f"train_df: {len(train_df):,} rows | "
        f"embeddings: {len(movie_embeddings):,} movies"
    )

    if args.skip_phase1:
        if not CACHE_FILE.exists():
            raise FileNotFoundError(f"Cache not found: {CACHE_FILE}")
        log.info(f"Loading cached triples from {CACHE_FILE} ...")
        with open(CACHE_FILE, 'rb') as f:
            triples = pickle.load(f)
        log.info(f"Loaded {len(triples):,} triples.")
    else:
        # Always delete stale cache on fresh run — prevents poisoned-pool artifacts
        if CACHE_FILE.exists():
            log.info(f"Removing stale cache: {CACHE_FILE}")
            CACHE_FILE.unlink()
        triples = preprocess_and_cache(train_df, movie_embeddings)

    train_bc(triples, device)


if __name__ == '__main__':
    main()
