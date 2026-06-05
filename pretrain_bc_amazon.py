#!/usr/bin/env python3
"""
pretrain_bc_amazon.py
Behavioral Cloning pretraining for Kronos — Amazon CDs & Vinyl.

Adapted from pretrain_bc_kronos_25m.py. All logic is IDENTICAL.
Only these things change:
  1. Data / artifact paths  -> Amazon files
  2. itemId column          -> replaces movieId throughout
  3. RATING_COUNT_THRESHOLD -> 20 (Amazon N_min; ML-25M was 250)
  4. AVG_RATING_THRESHOLD   -> 3.5 (Amazon scale; ML-25M was 3.7)
  5. Candidate generators   -> candidate_generators_amazon
  6. Cache / checkpoint names -> amazon-specific

State vector layout is UNCHANGED (389-dim canonical).
Pool construction is UNCHANGED (40 items: BPR-20 + SBERT-20).

Realistic expectations for Amazon CDs & Vinyl:
  Phase 1 — Expert users : ~2,000-4,500 (depends on thresholds)
  Phase 1 — Triples      : ~40,000-100,000
  Phase 2 Epoch  1       : loss ~3.3,  top-1 ~10-15%
  Phase 2 Epoch 15       : loss ~2.8-3.1,  top-1 ~18-26%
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
from src.utils.candidate_generators_amazon import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
ARTIFACTS_PATH  = Path("artifacts")
DATA_PATH       = Path("data/processed")
TRAIN_FILE      = DATA_PATH      / "amazon_train_df.csv"
CACHE_FILE      = ARTIFACTS_PATH / "bc_training_data_amazon_v1.pkl"
CHECKPOINT_DIR  = ARTIFACTS_PATH / "models_bc_amazon"
CHECKPOINT_PATH = CHECKPOINT_DIR / "bc_baseline_agent_amazon.pth"
EMBEDDINGS_FILE = ARTIFACTS_PATH / "amazon_item_embeddings.pkl"

# Amazon is sparser than ML-25M — lower thresholds to get sufficient expert users
RATING_COUNT_THRESHOLD = 20    # ML-25M used 250; Amazon N_min is 20
AVG_RATING_THRESHOLD   = 3.5   # ML-25M used 3.7; Amazon ratings skew positive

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

# ══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# CANONICAL STATE VECTOR  (identical to pretrain_bc_kronos_25m.py)
# ══════════════════════════════════════════════════════════════════════════════
def build_state_vector(
    rating_count: int,
    avg_rating: float,
    recent_history_ids: list,
    item_embeddings: dict,
    session_length: int = 0,
    max_steps: int = MAX_STEPS,
) -> np.ndarray:
    scalars = np.array([
        rating_count / 2000.0,
        session_length / max_steps,
        0.0,
        0.0,
        avg_rating / 5.0,
    ], dtype=np.float32)

    recent = recent_history_ids[-HISTORY_WINDOW:]
    embs   = [item_embeddings[iid] for iid in recent if iid in item_embeddings]
    history_vec = (
        np.mean(embs, axis=0).astype(np.float32)
        if embs
        else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    )

    state_vec = np.concatenate([scalars, history_vec])
    assert state_vec.shape[0] == STATE_SIZE
    return state_vec

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING POOL BUILDER  (identical logic, works with ASIN strings)
# ══════════════════════════════════════════════════════════════════════════════
def build_training_pool(
    history_ids: list,
    target_item_id,
    bpr_primary: list,
    bpr_padding: list,
) -> tuple:
    sbert_cands = get_discovery_recommendations(
        history_ids[-HISTORY_WINDOW:], n=NUM_SBERT
    ) or []

    seen, pool = set(), []
    for iid in bpr_primary + sbert_cands + bpr_padding:
        if iid not in seen:
            seen.add(iid)
            pool.append(iid)
        if len(pool) == NUM_CANDIDATES:
            break

    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(random.choice(pool))

    if target_item_id not in pool:
        raise ValueError(f"Target {target_item_id} not in natural pool — skip.")

    label_idx = pool.index(target_item_id)
    return pool, label_idx

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — OFFLINE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_and_cache(train_df: pd.DataFrame, item_embeddings: dict) -> list:
    log.info(
        "Phase 1 — Amazon BC: canonical state, BPR cached per user, "
        "natural pool order, realizable only..."
    )

    user_stats = train_df.groupby("userId").agg(
        rating_count=("rating", "size"),
        avg_rating=("rating", "mean"),
    )

    expert_ids = set(
        user_stats[
            (user_stats["rating_count"] >= RATING_COUNT_THRESHOLD) &
            (user_stats["avg_rating"]    >= AVG_RATING_THRESHOLD)
        ].index
    )
    log.info(
        f"Expert users : {len(expert_ids):,}  "
        f"(threshold: >={RATING_COUNT_THRESHOLD} ratings, avg >={AVG_RATING_THRESHOLD})"
    )

    expert_df = train_df[train_df["userId"].isin(expert_ids)]
    triples = []
    skipped_bpr = skipped_not_realizable = skipped_error = 0

    for user_id, group in tqdm(
        expert_df.groupby("userId"),
        desc="Building triples",
        total=len(expert_ids),
    ):
        bpr_all = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
        if not bpr_all:
            skipped_bpr += 1
            continue

        bpr_primary = bpr_all[:NUM_BPR]
        bpr_padding = bpr_all[NUM_BPR:]

        history          = group.sort_values("timestamp")
        item_ids         = history["itemId"].tolist()
        user_total_count = int(user_stats.loc[user_id, "rating_count"])
        user_avg_rating  = float(user_stats.loc[user_id, "avg_rating"])

        for t in range(1, len(item_ids)):
            context_ids = item_ids[:t]
            target_id   = item_ids[t]

            try:
                pool, label_idx = build_training_pool(
                    history_ids    = context_ids,
                    target_item_id = target_id,
                    bpr_primary    = bpr_primary,
                    bpr_padding    = bpr_padding,
                )
            except ValueError:
                skipped_not_realizable += 1
                continue
            except Exception as exc:
                log.debug(f"Skip user={user_id} t={t}: {exc}")
                skipped_error += 1
                continue

            state_vec = build_state_vector(
                rating_count       = user_total_count,
                avg_rating         = user_avg_rating,
                recent_history_ids = context_ids,
                item_embeddings    = item_embeddings,
                session_length     = 0,
                max_steps          = MAX_STEPS,
            )

            triples.append((state_vec, pool, label_idx))

    total_steps      = len(triples) + skipped_not_realizable + skipped_error
    realization_rate = len(triples) / max(total_steps, 1) * 100.0

    log.info(
        f"Triples built        : {len(triples):,}\n"
        f"  Realizable steps   : {len(triples):,}  ({realization_rate:.1f}%)\n"
        f"  Not in pool (skip) : {skipped_not_realizable:,}\n"
        f"  Error (skip)       : {skipped_error:,}\n"
        f"  No BPR (user skip) : {skipped_bpr:,}"
    )

    if len(triples) < 10_000:
        log.warning(
            f"Only {len(triples):,} triples — consider lowering "
            f"RATING_COUNT_THRESHOLD / AVG_RATING_THRESHOLD."
        )

    labels     = [t[2] for t in triples]
    bpr_zone   = sum(1 for l in labels if l < NUM_BPR)  / max(len(labels), 1) * 100
    sbert_zone = sum(1 for l in labels if l >= NUM_BPR) / max(len(labels), 1) * 100
    log.info(
        f"Label distribution:\n"
        f"  mean={np.mean(labels):.2f}  std={np.std(labels):.2f}\n"
        f"  BPR zone   (pos 0-19)  : {bpr_zone:.1f}%\n"
        f"  SBERT zone (pos 20-39) : {sbert_zone:.1f}%"
    )

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(triples, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"Cache saved -> {CACHE_FILE}")
    return triples

# ══════════════════════════════════════════════════════════════════════════════
# DATASET  (identical to ML-25M version)
# ══════════════════════════════════════════════════════════════════════════════
class BCDataset(Dataset):
    def __init__(self, triples: list):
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
# PHASE 2 — GPU TRAINING  (identical to ML-25M version)
# ══════════════════════════════════════════════════════════════════════════════
def train_bc(triples: list, device: torch.device) -> None:
    log.info("Phase 2 — GPU training (Amazon BC: canonical state, natural pool order)...")

    dataset = BCDataset(triples)
    loader  = DataLoader(
        dataset,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = NUM_WORKERS,
        pin_memory  = (device.type == "cuda"),
    )

    model = SlateGenerator(
        state_size     = STATE_SIZE,
        embedding_dim  = EMBEDDING_DIM,
        hidden_dim     = HIDDEN_DIM,
        num_candidates = NUM_CANDIDATES,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.1)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")

    random_baseline_acc = 100.0 / NUM_CANDIDATES  # 2.5%
    log.info(
        f"Params        : {sum(p.numel() for p in model.parameters()):,}\n"
        f"Batches/epoch : {len(loader):,}\n"
        f"Random top-1  : {random_baseline_acc:.1f}%\n"
        f"Target top-1  : 18-26% by epoch 15"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for state_vec, label_idx in loader:
            state_vec = state_vec.to(device)
            label_idx = label_idx.to(device)
            B = state_vec.size(0)

            h             = torch.zeros(B, HIDDEN_DIM,    device=device)
            c             = torch.zeros(B, HIDDEN_DIM,    device=device)
            prev_item_emb = torch.zeros(B, EMBEDDING_DIM, device=device)

            action_logits, _ = model(
                user_state_vec      = state_vec,
                prev_item_embedding = prev_item_emb,
                hidden_state        = (h, c),
            )  # (B, 40)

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

        log.info(
            f"Epoch {epoch:02d}/{EPOCHS}  "
            f"loss={avg_loss:.4f}  "
            f"top1_acc={acc:.2f}%  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        if epoch == 1:
            if acc > 50.0:
                log.warning(f"  WARNING  Epoch 1 acc {acc:.1f}% too high — check for leakage.")
            elif acc <= random_baseline_acc + 1.0:
                log.warning(f"  WARNING  Epoch 1 acc {acc:.1f}% at random floor — state mismatch?")
            else:
                log.info(f"  OK  Epoch 1 acc {acc:.1f}% — model is learning.")

        if avg_loss < best_loss:
            best_loss = avg_loss
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            log.info(f"  Best model -> {CHECKPOINT_PATH}")

    log.info(
        f"Training complete.\n"
        f"  Best loss  : {best_loss:.4f}\n"
        f"  Checkpoint : {CHECKPOINT_PATH}"
    )

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="BC pretraining for Kronos on Amazon")
    parser.add_argument("--skip-phase1", action="store_true",
                        help="Skip preprocessing and load existing cache.")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    train_df        = pd.read_csv(TRAIN_FILE)
    item_embeddings = joblib.load(EMBEDDINGS_FILE)
    log.info(
        f"amazon_train_df : {len(train_df):,} rows\n"
        f"item_embeddings : {len(item_embeddings):,} items"
    )

    if not args.skip_phase1 and CACHE_FILE.exists():
        log.info(f"Removing stale cache: {CACHE_FILE}")
        CACHE_FILE.unlink()

    if args.skip_phase1:
        if not CACHE_FILE.exists():
            raise FileNotFoundError(f"Cache not found: {CACHE_FILE}")
        log.info(f"Loading cached triples from {CACHE_FILE} ...")
        with open(CACHE_FILE, "rb") as f:
            triples = pickle.load(f)
        log.info(f"Loaded {len(triples):,} triples.")
    else:
        triples = preprocess_and_cache(train_df, item_embeddings)

    train_bc(triples, device)

if __name__ == "__main__":
    main()
