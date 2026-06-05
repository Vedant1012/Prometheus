#!/usr/bin/env python3
"""
pretrain_bc_yelp.py
Behavioral Cloning pretraining for Kronos — Yelp dataset.

Adapted from pretrain_bc_amazon.py. All logic is IDENTICAL.
Only data/artifact paths change to Yelp files.
"""

import os, sys, random, pickle, logging, argparse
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
from src.utils.candidate_generators_yelp import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
ARTIFACTS_PATH  = Path("artifacts")
DATA_PATH       = Path("data/processed")
TRAIN_FILE      = DATA_PATH      / "yelp_train_df.csv"
CACHE_FILE      = ARTIFACTS_PATH / "bc_training_data_yelp_v1.pkl"
CHECKPOINT_DIR  = ARTIFACTS_PATH / "models_bc_yelp"
CHECKPOINT_PATH = CHECKPOINT_DIR / "bc_baseline_agent_yelp.pth"
EMBEDDINGS_FILE = ARTIFACTS_PATH / "yelp_item_embeddings.pkl"

RATING_COUNT_THRESHOLD = 20
AVG_RATING_THRESHOLD   = 3.5

NUM_BPR         = 20
NUM_SBERT       = 20
NUM_CANDIDATES  = NUM_BPR + NUM_SBERT   # 40
BPR_FETCH_SIZE  = NUM_CANDIDATES * 3    # 120

HISTORY_WINDOW  = 5
STATE_SIZE      = 389
EMBEDDING_DIM   = 384
HIDDEN_DIM      = 256
MAX_STEPS       = 20

EPOCHS          = 15
BATCH_SIZE      = 512
LR              = 1e-3
SEED            = 42
NUM_WORKERS     = 0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# CANONICAL STATE VECTOR
# ══════════════════════════════════════════════════════════════════════════════
def build_state_vector(
    rating_count, avg_rating, recent_history_ids,
    item_embeddings, session_length=0, max_steps=MAX_STEPS,
):
    scalars = np.array([
        rating_count / 2000.0,
        session_length / max_steps,
        0.0, 0.0,
        avg_rating / 5.0,
    ], dtype=np.float32)

    recent = recent_history_ids[-HISTORY_WINDOW:]
    embs   = [item_embeddings[iid] for iid in recent if iid in item_embeddings]
    history_vec = (
        np.mean(embs, axis=0).astype(np.float32)
        if embs else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    )
    state_vec = np.concatenate([scalars, history_vec])
    assert state_vec.shape[0] == STATE_SIZE
    return state_vec

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING POOL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_training_pool(history_ids, target_item_id, bpr_primary, bpr_padding):
    sbert_cands = get_discovery_recommendations(
        history_ids[-HISTORY_WINDOW:], n=NUM_SBERT
    ) or []

    seen, pool = set(), []
    for iid in bpr_primary + sbert_cands + bpr_padding:
        if iid not in seen:
            seen.add(iid); pool.append(iid)
        if len(pool) == NUM_CANDIDATES: break

    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(random.choice(pool))

    if target_item_id not in pool:
        raise ValueError(f"Target {target_item_id} not in natural pool — skip.")

    label_idx = pool.index(target_item_id)
    return pool, label_idx

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — OFFLINE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_and_cache(train_df, item_embeddings):
    log.info("Phase 1 — Yelp BC: building expert triples...")

    user_stats = train_df.groupby("userId").agg(
        rating_count=("rating", "size"),
        avg_rating=("rating", "mean"),
    )
    expert_ids = set(
        user_stats[
            (user_stats["rating_count"] >= RATING_COUNT_THRESHOLD) &
            (user_stats["avg_rating"]   >= AVG_RATING_THRESHOLD)
        ].index
    )
    log.info(f"Expert users: {len(expert_ids):,}")

    expert_df = train_df[train_df["userId"].isin(expert_ids)]
    triples = []
    skipped_bpr = skipped_not_realizable = skipped_error = 0

    for user_id, group in tqdm(
        expert_df.groupby("userId"), desc="Building triples", total=len(expert_ids),
    ):
        bpr_all = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
        if not bpr_all:
            skipped_bpr += 1; continue

        bpr_primary = bpr_all[:NUM_BPR]
        bpr_padding = bpr_all[NUM_BPR:]
        history     = group.sort_values("timestamp")
        item_ids    = history["itemId"].tolist()
        user_total  = int(user_stats.loc[user_id, "rating_count"])
        user_avg    = float(user_stats.loc[user_id, "avg_rating"])

        for t in range(1, len(item_ids)):
            context_ids = item_ids[:t]
            target_id   = item_ids[t]
            try:
                pool, label_idx = build_training_pool(
                    context_ids, target_id, bpr_primary, bpr_padding,
                )
            except ValueError:
                skipped_not_realizable += 1; continue
            except Exception:
                skipped_error += 1; continue

            state_vec = build_state_vector(
                user_total, user_avg, context_ids, item_embeddings,
            )
            triples.append((state_vec, pool, label_idx))

    log.info(f"Triples built: {len(triples):,}")
    log.info(f"  Not realizable: {skipped_not_realizable:,}, No BPR: {skipped_bpr:,}")

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(triples, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"Cache saved -> {CACHE_FILE}")
    return triples

# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════
class BCDataset(Dataset):
    def __init__(self, triples):
        self.triples = triples
    def __len__(self):
        return len(self.triples)
    def __getitem__(self, idx):
        state_vec, _pool, label_idx = self.triples[idx]
        return (
            torch.tensor(state_vec, dtype=torch.float32),
            torch.tensor(label_idx, dtype=torch.long),
        )

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — GPU TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train_bc(triples, device):
    log.info("Phase 2 — GPU training (Yelp BC)...")

    dataset = BCDataset(triples)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.1)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")

    log.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for state_vec, label_idx in loader:
            state_vec = state_vec.to(device)
            label_idx = label_idx.to(device)
            B = state_vec.size(0)

            h = torch.zeros(B, HIDDEN_DIM, device=device)
            c = torch.zeros(B, HIDDEN_DIM, device=device)
            prev_item_emb = torch.zeros(B, EMBEDDING_DIM, device=device)

            action_logits, _ = model(state_vec, prev_item_emb, (h, c))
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
        acc      = correct / total * 100.0

        log.info(f"Epoch {epoch:02d}/{EPOCHS}  loss={avg_loss:.4f}  "
                 f"top1_acc={acc:.2f}%  lr={scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            log.info(f"  Best model -> {CHECKPOINT_PATH}")

    log.info(f"Training complete. Best loss: {best_loss:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-phase1", action="store_true")
    args = parser.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    train_df        = pd.read_csv(TRAIN_FILE)
    item_embeddings = joblib.load(EMBEDDINGS_FILE)
    log.info(f"yelp_train_df: {len(train_df):,} rows, embeddings: {len(item_embeddings):,}")

    if not args.skip_phase1 and CACHE_FILE.exists():
        CACHE_FILE.unlink()

    if args.skip_phase1:
        with open(CACHE_FILE, "rb") as f:
            triples = pickle.load(f)
        log.info(f"Loaded {len(triples):,} cached triples.")
    else:
        triples = preprocess_and_cache(train_df, item_embeddings)

    train_bc(triples, device)

if __name__ == "__main__":
    main()
