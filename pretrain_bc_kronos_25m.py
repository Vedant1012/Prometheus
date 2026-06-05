# #!/usr/bin/env python3
# """
# pretrain_bc_kronos_25m.py
# Behavioral Cloning pretraining for Kronos — MovieLens-25M.

# HONEST VERSION: No force-include. Only trains on realizable steps where
# target naturally appears in BPR+SBERT candidate pool.

# Pipeline:
#   Phase 1 (CPU):
#     - Build (state_vec[389], candidate_ids[40], label_idx) triples
#     - Cache to artifacts/bc_training_data_25m.pkl
#     - Skip examples where target not in natural pool

#   Phase 2 (GPU):
#     - Train SlateGenerator(state_size=389, embedding_dim=384,
#                            hidden_dim=256, num_candidates=40)
#     - Save best model to artifacts/models_act2/bc_baseline_agent_25m.pth
# """

# import os, sys, random, pickle, logging, argparse
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from torch.optim import Adam
# from torch.optim.lr_scheduler import CosineAnnealingLR
# import joblib
# from tqdm import tqdm

# # Script lives at project root: PROJECT_PROMETHEUS/
# sys.path.insert(0, str(Path(__file__).resolve().parent))

# from src.imitation_learning.generator import SlateGenerator
# from src.utils.candidate_generators import (
#     get_precision_recommendations,   # BPR
#     get_discovery_recommendations,   # SBERT
# )

# # ══════════════════════════════════════════════════════════════════════════════
# # CONFIGURATION
# # ══════════════════════════════════════════════════════════════════════════════
# ARTIFACTS_PATH  = Path("artifacts")
# DATA_PATH       = Path("data/processed")
# TRAIN_FILE      = DATA_PATH      / "train_df.csv"
# CACHE_FILE      = ARTIFACTS_PATH / "bc_training_data_25m.pkl"
# CHECKPOINT_DIR  = ARTIFACTS_PATH / "models_act2"
# CHECKPOINT_PATH = CHECKPOINT_DIR / "bc_baseline_agent_25m.pth"
# EMBEDDINGS_FILE = ARTIFACTS_PATH / "movie_embeddings.pkl"

# RATING_COUNT_THRESHOLD = 250
# AVG_RATING_THRESHOLD   = 3.7

# NUM_BPR         = 20
# NUM_SBERT       = 20
# NUM_CANDIDATES  = NUM_BPR + NUM_SBERT   # 40
# BPR_FETCH_SIZE  = NUM_CANDIDATES * 3    # 120 — one call, slice for padding

# HISTORY_WINDOW  = 5
# STATE_SIZE      = 389    # 5 scalars + 384-dim SBERT history embedding
# EMBEDDING_DIM   = 384
# HIDDEN_DIM      = 256

# EPOCHS          = 15
# BATCH_SIZE      = 512
# LR              = 1e-3
# SEED            = 42
# NUM_WORKERS     = 0      # WSL/Windows safe

# # ══════════════════════════════════════════════════════════════════════════════
# # LOGGING
# # ══════════════════════════════════════════════════════════════════════════════
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s  %(levelname)-8s  %(message)s",
#     handlers=[logging.StreamHandler()],
# )
# log = logging.getLogger(__name__)

# # ══════════════════════════════════════════════════════════════════════════════
# # STATE VECTOR (389-dim — matches slate_env.reset() semantics)
# # ══════════════════════════════════════════════════════════════════════════════
# def build_state_vector(
#     rating_count: int,
#     avg_rating: float,
#     recent_history_ids: list,
#     movie_embeddings: dict,
# ) -> np.ndarray:
#     """
#     Layout:
#         [0]  rating_count      — total training ratings for this user
#         [1]  avg_rating        — mean rating over training history
#         [2]  session_length    — 0.0 for BC pretraining
#         [3]  time_since_last   — 0.0 (unused, stays zero)
#         [4]  genre_diversity   — 0.0 (unused, stays zero)
#         [5:] mean SBERT embedding over last-5 history items (384-dim)
#     Total: 5 + 384 = 389.
#     """
#     scalars = np.array(
#         [float(rating_count), float(avg_rating), 0.0, 0.0, 0.0],
#         dtype=np.float32,
#     )

#     recent = recent_history_ids[-HISTORY_WINDOW:]
#     embs   = [movie_embeddings[mid] for mid in recent if mid in movie_embeddings]
#     history_vec = (
#         np.mean(embs, axis=0).astype(np.float32)
#         if embs
#         else np.zeros(EMBEDDING_DIM, dtype=np.float32)
#     )

#     state_vec = np.concatenate([scalars, history_vec])  # (389,)
#     assert state_vec.shape[0] == STATE_SIZE, (
#         f"State dim mismatch: got {state_vec.shape[0]}, expected {STATE_SIZE}"
#     )
#     return state_vec

# # ══════════════════════════════════════════════════════════════════════════════
# # CANDIDATE POOL BUILDER (HONEST — no force-include)
# # ══════════════════════════════════════════════════════════════════════════════
# def build_candidate_pool(
#     user_id: int,
#     history_ids: list,
#     target_movie_id: int,
# ) -> tuple:
#     """
#     Build a 40-item candidate pool and return (pool, label_idx).

#     Design:
#       - One BPR call with n=120.
#       - First 20 BPR + 20 SBERT for primary pool, BPR tail for padding.
#       - Raises KeyError if target not in natural pool (honest BC).
#       - If still < 40 items, pad by duplicating random items.
#     """
#     # One BPR call; reuse tail for padding
#     bpr_all     = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
#     bpr_primary = bpr_all[:NUM_BPR]
#     bpr_padding = bpr_all[NUM_BPR:]

#     sbert_cands = get_discovery_recommendations(history_ids, n=NUM_SBERT) or []

#     seen, pool = set(), []
#     for mid in bpr_primary + sbert_cands:
#         if mid not in seen:
#             seen.add(mid)
#             pool.append(mid)
#         if len(pool) == NUM_CANDIDATES:
#             break

#     # Pad using BPR tail
#     if len(pool) < NUM_CANDIDATES:
#         for mid in bpr_padding:
#             if mid not in seen:
#                 seen.add(mid)
#                 pool.append(mid)
#             if len(pool) == NUM_CANDIDATES:
#                 break

#     # HONEST: Skip if target not in natural pool
#     if target_movie_id not in pool:
#         raise KeyError("target_not_in_pool")

#     # Extreme corner: if still short, pad by duplication (harmless noise)
#     while len(pool) < NUM_CANDIDATES and len(pool) > 0:
#         pool.append(random.choice(pool))

#     # Debug log if duplication ever triggers
#     if len(pool) < NUM_CANDIDATES:
#         log.debug(
#             f"Duplication padding for user={user_id}, "
#             f"pre-pad unique pool size={len(seen)}"
#         )

#     if not pool:
#         raise RuntimeError(f"Empty candidate pool for user_id={user_id}")

#     pool      = pool[:NUM_CANDIDATES]
#     label_idx = pool.index(target_movie_id)
#     return pool, label_idx

# # ══════════════════════════════════════════════════════════════════════════════
# # PHASE 1 — OFFLINE PREPROCESSING (CPU, run once)
# # ══════════════════════════════════════════════════════════════════════════════
# def preprocess_and_cache(train_df: pd.DataFrame, movie_embeddings: dict) -> list:
#     """
#     Build BC training triples:
#         (state_vec[389], candidate_ids[40], label_idx) per step.

#     rating_count and avg_rating are fixed per user (full training history),
#     matching environment reset() semantics.
#     """
#     log.info("Phase 1 — building BC training triples from expert users (HONEST)...")

#     # Per-user stats used both for expert selection and fixed state features
#     user_stats = train_df.groupby("userId").agg(
#         rating_count=("rating", "size"),
#         avg_rating=("rating", "mean"),
#     )

#     expert_ids = set(
#         user_stats[
#             (user_stats["rating_count"] > RATING_COUNT_THRESHOLD)
#             & (user_stats["avg_rating"]   > AVG_RATING_THRESHOLD)
#         ].index
#     )
#     log.info(f"Expert users: {len(expert_ids):,}")

#     expert_df = train_df[train_df["userId"].isin(expert_ids)]
#     triples, skipped = [], 0

#     for user_id, group in tqdm(
#         expert_df.groupby("userId"),
#         desc="Building triples",
#         total=len(expert_ids),
#     ):
#         history   = group.sort_values("timestamp")
#         movie_ids = history["movieId"].tolist()

#         user_total_count = int(user_stats.loc[user_id, "rating_count"])
#         user_avg_rating  = float(user_stats.loc[user_id, "avg_rating"])

#         for t in range(1, len(movie_ids)):
#             context_ids = movie_ids[:t]
#             target_id   = movie_ids[t]

#             state_vec = build_state_vector(
#                 rating_count       = user_total_count,
#                 avg_rating         = user_avg_rating,
#                 recent_history_ids = context_ids,
#                 movie_embeddings   = movie_embeddings,
#             )

#             try:
#                 pool, label_idx = build_candidate_pool(
#                     user_id         = user_id,
#                     history_ids     = context_ids,
#                     target_movie_id = target_id,
#                 )
#             except KeyError:
#                 # Target not in natural pool — skip honestly
#                 skipped += 1
#                 continue
#             except Exception as exc:
#                 log.debug(f"Skip user={user_id} t={t}: {exc}")
#                 skipped += 1
#                 continue

#             triples.append((state_vec, pool, label_idx))

#     coverage_rate = len(triples) / max(len(triples) + skipped, 1) * 100
#     log.info(
#         f"Triples: {len(triples):,}  |  "
#         f"Skipped (target not in pool): {skipped:,}  |  "
#         f"Natural coverage: {coverage_rate:.1f}%"
#     )

#     if len(triples) < 1000:
#         log.warning(
#             f"Very few training examples ({len(triples)}). "
#             f"BC may underfit. Consider lowering expert thresholds."
#         )

#     ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
#     with open(CACHE_FILE, "wb") as f:
#         pickle.dump(triples, f, protocol=pickle.HIGHEST_PROTOCOL)
#     log.info(f"Cache saved → {CACHE_FILE}")
#     return triples

# # ══════════════════════════════════════════════════════════════════════════════
# # DATASET — BC only needs (state_vec, label_idx)
# # ══════════════════════════════════════════════════════════════════════════════
# class BCDataset(Dataset):
#     def __init__(self, triples: list):
#         self.triples = triples

#     def __len__(self):
#         return len(self.triples)

#     def __getitem__(self, idx):
#         state_vec, _candidate_ids, label_idx = self.triples[idx]
#         return (
#             torch.tensor(state_vec, dtype=torch.float32),  # (389,)
#             torch.tensor(label_idx, dtype=torch.long),     # scalar in [0, 39]
#         )

# # ══════════════════════════════════════════════════════════════════════════════
# # PHASE 2 — GPU TRAINING
# # ══════════════════════════════════════════════════════════════════════════════
# def train_bc(triples: list, device: torch.device) -> None:
#     log.info("Phase 2 — GPU training (HONEST BC)...")

#     dataset = BCDataset(triples)
#     loader  = DataLoader(
#         dataset,
#         batch_size = BATCH_SIZE,
#         shuffle    = True,
#         num_workers= NUM_WORKERS,
#         pin_memory = (device.type == "cuda"),
#     )

#     model = SlateGenerator(
#         state_size     = STATE_SIZE,      # 389
#         embedding_dim  = EMBEDDING_DIM,   # 384 (SBERT)
#         hidden_dim     = HIDDEN_DIM,      # 256
#         num_candidates = NUM_CANDIDATES,  # 40
#     ).to(device)

#     optimizer = Adam(model.parameters(), lr=LR)
#     scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.1)
#     criterion = nn.CrossEntropyLoss()
#     best_loss = float("inf")

#     log.info(
#         f"Params: {sum(p.numel() for p in model.parameters()):,}  |  "
#         f"Batches/epoch: {len(loader):,}"
#     )

#     for epoch in range(1, EPOCHS + 1):
#         model.train()
#         epoch_loss, correct, total = 0.0, 0, 0

#         for state_vec, label_idx in loader:
#             state_vec = state_vec.to(device)   # (B, 389)
#             label_idx = label_idx.to(device)   # (B,)
#             B = state_vec.size(0)

#             h             = torch.zeros(B, HIDDEN_DIM,   device=device)
#             c             = torch.zeros(B, HIDDEN_DIM,   device=device)
#             prev_item_emb = torch.zeros(B, EMBEDDING_DIM, device=device)

#             # SlateGenerator.forward returns (action_logits, new_hidden_state)
#             action_logits, _ = model(
#                 user_state_vec      = state_vec,
#                 prev_item_embedding = prev_item_emb,
#                 hidden_state        = (h, c),
#             )  # (B, 40)

#             loss = criterion(action_logits, label_idx)

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             epoch_loss += loss.item() * B
#             correct    += (action_logits.argmax(dim=-1) == label_idx).sum().item()
#             total      += B

#         scheduler.step()
#         avg_loss = epoch_loss / total
#         acc      = correct / total * 100.0
#         log.info(
#             f"Epoch {epoch:02d}/{EPOCHS}  "
#             f"loss={avg_loss:.4f}  "
#             f"top1_acc={acc:.2f}%  "
#             f"lr={scheduler.get_last_lr()[0]:.2e}"
#         )

#         # Sanity check: detect fake high accuracy early
#         if epoch == 1 and acc > 50:
#             log.warning(
#                 f"  ⚠️  Epoch 1 accuracy {acc:.1f}% is suspiciously high. "
#                 f"Check for data leakage or stale cache."
#             )

#         if avg_loss < best_loss:
#             best_loss = avg_loss
#             CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
#             torch.save(model.state_dict(), CHECKPOINT_PATH)
#             log.info(f"  ✓ Best model → {CHECKPOINT_PATH}")

#     log.info(f"Training complete. Best loss: {best_loss:.4f}")
#     log.info(f"BC checkpoint ready: {CHECKPOINT_PATH}")

# # ══════════════════════════════════════════════════════════════════════════════
# # MAIN
# # ══════════════════════════════════════════════════════════════════════════════
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--skip-phase1",
#         action="store_true",
#         help="Skip preprocessing and load existing cache.",
#     )
#     args = parser.parse_args()

#     random.seed(SEED)
#     np.random.seed(SEED)
#     torch.manual_seed(SEED)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     log.info(f"Device: {device}")

#     train_df         = pd.read_csv(TRAIN_FILE)
#     movie_embeddings = joblib.load(EMBEDDINGS_FILE)
#     log.info(
#         f"train_df: {len(train_df):,} rows  |  "
#         f"embeddings: {len(movie_embeddings):,} movies"
#     )

#     # CRITICAL: Delete stale cache from old force-include runs
#     if CACHE_FILE.exists() and not args.skip_phase1:
#         log.info(f"Removing stale cache from previous run: {CACHE_FILE}")
#         CACHE_FILE.unlink()

#     if args.skip_phase1:
#         if not CACHE_FILE.exists():
#             raise FileNotFoundError(f"Cache not found: {CACHE_FILE}")
#         log.info(f"Loading cached triples from {CACHE_FILE} …")
#         with open(CACHE_FILE, "rb") as f:
#             triples = pickle.load(f)
#         log.info(f"Loaded {len(triples):,} triples.")
#     else:
#         triples = preprocess_and_cache(train_df, movie_embeddings)

#     train_bc(triples, device)

# if __name__ == "__main__":
#     main()





#!/usr/bin/env python3
"""
pretrain_bc_kronos_25m.py
Behavioral Cloning pretraining for Kronos — MovieLens-25M.

BC-V3 FINAL: Natural pool order, BPR cached per user, canonical state vector.

CRITICAL FIX from previous versions:
  State vector now matches state_to_vector() used by ALL other agents
  (Kronos, Pure AIRL, Naive RL) in train_composition_agent.py:

    [0]  rating_count / 2000.0       — normalized
    [1]  session_length / max_steps  — 0.0 at pretraining time
    [2]  time_since_last             — 0.0
    [3]  genre_diversity             — 0.0
    [4]  avg_rating / 5.0            — normalized
    [5:] mean SBERT embedding last-5 (384-dim)

  Previous build_state_vector had wrong feature ORDER and raw (un-normalized)
  values, causing BC to receive a completely different input distribution
  than what it saw during evaluation.

Realistic expectations:
  Phase 1 — Expert users : ~4,770
  Phase 1 — Triples      : ~90,000–110,000
  Phase 1 — Runtime      : ~35–40 min
  Phase 2 Epoch  1       : loss ~3.3,  top-1 ~12–15%
  Phase 2 Epoch 15       : loss ~2.8–3.1,  top-1 ~20–28%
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
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
ARTIFACTS_PATH  = Path("artifacts")
DATA_PATH       = Path("data/processed")
TRAIN_FILE      = DATA_PATH      / "train_df.csv"
CACHE_FILE      = ARTIFACTS_PATH / "bc_training_data_25m_v4.pkl"   # v4 — canonical state
CHECKPOINT_DIR  = ARTIFACTS_PATH / "models_act2"
CHECKPOINT_PATH = CHECKPOINT_DIR / "bc_baseline_agent_25m.pth"
EMBEDDINGS_FILE = ARTIFACTS_PATH / "movie_embeddings.pkl"

RATING_COUNT_THRESHOLD = 250
AVG_RATING_THRESHOLD   = 3.7

NUM_BPR         = 20
NUM_SBERT       = 20
NUM_CANDIDATES  = NUM_BPR + NUM_SBERT   # 40
BPR_FETCH_SIZE  = NUM_CANDIDATES * 3    # 120

HISTORY_WINDOW  = 5
STATE_SIZE      = 389
EMBEDDING_DIM   = 384
HIDDEN_DIM      = 256
MAX_STEPS       = 20          # matches SlateRecSimEnvironment.max_steps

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
# CANONICAL STATE VECTOR
# Matches state_to_vector() in train_composition_agent.py EXACTLY.
# All agents (BC, Kronos, AIRL, Naive RL) must use identical feature layout.
# ══════════════════════════════════════════════════════════════════════════════
def build_state_vector(
    rating_count: int,
    avg_rating: float,
    recent_history_ids: list,
    movie_embeddings: dict,
    session_length: int = 0,
    max_steps: int = MAX_STEPS,
) -> np.ndarray:
    """
    Canonical 389-dim state vector.

    Feature layout (identical to state_to_vector in train_composition_agent.py):
        [0]  rating_count / 2000.0       — norm_rating_count
        [1]  session_length / max_steps  — norm_session_length  (0.0 at pretraining)
        [2]  time_since_last             — 0.0 (unused placeholder)
        [3]  genre_diversity             — 0.0 (unused placeholder)
        [4]  avg_rating / 5.0            — norm_avg_rating
        [5:] mean SBERT embedding over last-5 items (384-dim)
    Total: 5 + 384 = 389
    """
    scalars = np.array([
        rating_count / 2000.0,            # [0] norm_rating_count
        session_length / max_steps,       # [1] norm_session_length — 0.0 here
        0.0,                              # [2] time_since_last
        0.0,                              # [3] genre_diversity
        avg_rating / 5.0,                 # [4] norm_avg_rating
    ], dtype=np.float32)

    recent = recent_history_ids[-HISTORY_WINDOW:]
    embs   = [movie_embeddings[mid] for mid in recent if mid in movie_embeddings]
    history_vec = (
        np.mean(embs, axis=0).astype(np.float32)
        if embs
        else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    )

    state_vec = np.concatenate([scalars, history_vec])  # (389,)
    assert state_vec.shape[0] == STATE_SIZE, (
        f"State dim mismatch: got {state_vec.shape[0]}, expected {STATE_SIZE}"
    )
    return state_vec


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING POOL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_training_pool(
    history_ids: list,
    target_movie_id: int,
    bpr_primary: list,
    bpr_padding: list,
) -> tuple:
    """
    Build natural 40-item pool in BPR+SBERT order (no shuffle).

    Natural pool semantics:
      positions  0–19  = BPR items  (precision, affinity-ranked — cached per user)
      positions 20–39  = SBERT items (discovery, semantic similarity to history)

    SlateGenerator scores positions 0–39. Natural order gives consistent
    positional semantics the model can learn from.

    Only realizable examples (target naturally in pool) are used — no
    force-include, no oracle injection.

    Raises:
        ValueError if target not in natural pool → caller skips this step.
    """
    sbert_cands = get_discovery_recommendations(
        history_ids[-HISTORY_WINDOW:], n=NUM_SBERT
    ) or []

    seen, pool = set(), []
    for mid in bpr_primary + sbert_cands + bpr_padding:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break

    # Pad by duplication only as last resort
    while len(pool) < NUM_CANDIDATES and len(pool) > 0:
        pool.append(random.choice(pool))

    if target_movie_id not in pool:
        raise ValueError(f"Target {target_movie_id} not in natural pool — skip.")

    label_idx = pool.index(target_movie_id)
    return pool, label_idx


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — OFFLINE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_and_cache(train_df: pd.DataFrame, movie_embeddings: dict) -> list:
    """
    Build BC training triples: (state_vec[389], pool[40], label_idx).

    BPR cached once per user. SBERT called per step.
    Only realizable steps (target in natural BPR+SBERT pool) produce triples.
    """
    log.info(
        "Phase 1 — BC-V4: canonical state vector, BPR cached per user, "
        "natural pool order, realizable only..."
    )

    user_stats = train_df.groupby("userId").agg(
        rating_count=("rating", "size"),
        avg_rating=("rating", "mean"),
    )

    expert_ids = set(
        user_stats[
            (user_stats["rating_count"] > RATING_COUNT_THRESHOLD)
            & (user_stats["avg_rating"]   > AVG_RATING_THRESHOLD)
        ].index
    )
    log.info(
        f"Expert users : {len(expert_ids):,}  "
        f"(threshold: >{RATING_COUNT_THRESHOLD} ratings, avg >{AVG_RATING_THRESHOLD})"
    )

    expert_df = train_df[train_df["userId"].isin(expert_ids)]
    triples = []
    skipped_bpr = skipped_not_realizable = skipped_error = 0

    for user_id, group in tqdm(
        expert_df.groupby("userId"),
        desc="Building triples",
        total=len(expert_ids),
    ):
        # ── BPR cached ONCE per user ───────────────────────────────────────
        bpr_all = get_precision_recommendations(user_id, n=BPR_FETCH_SIZE) or []
        if not bpr_all:
            skipped_bpr += 1
            continue

        bpr_primary = bpr_all[:NUM_BPR]
        bpr_padding = bpr_all[NUM_BPR:]

        history          = group.sort_values("timestamp")
        movie_ids        = history["movieId"].tolist()
        user_total_count = int(user_stats.loc[user_id, "rating_count"])
        user_avg_rating  = float(user_stats.loc[user_id, "avg_rating"])

        # ── Per-step loop ──────────────────────────────────────────────────
        for t in range(1, len(movie_ids)):
            context_ids = movie_ids[:t]
            target_id   = movie_ids[t]

            try:
                pool, label_idx = build_training_pool(
                    history_ids     = context_ids,
                    target_movie_id = target_id,
                    bpr_primary     = bpr_primary,
                    bpr_padding     = bpr_padding,
                )
            except ValueError:
                skipped_not_realizable += 1
                continue
            except Exception as exc:
                log.debug(f"Skip user={user_id} t={t}: {exc}")
                skipped_error += 1
                continue

            # ── Canonical state vector — matches state_to_vector() exactly ─
            state_vec = build_state_vector(
                rating_count       = user_total_count,
                avg_rating         = user_avg_rating,
                recent_history_ids = context_ids,
                movie_embeddings   = movie_embeddings,
                session_length     = 0,
                max_steps          = MAX_STEPS,
            )

            triples.append((state_vec, pool, label_idx))

    total_steps       = len(triples) + skipped_not_realizable + skipped_error
    realization_rate  = len(triples) / max(total_steps, 1) * 100.0

    log.info(
        f"Triples built        : {len(triples):,}\n"
        f"  Realizable steps   : {len(triples):,}  ({realization_rate:.1f}%)\n"
        f"  Not in pool (skip) : {skipped_not_realizable:,}\n"
        f"  Error (skip)       : {skipped_error:,}\n"
        f"  No BPR (user skip) : {skipped_bpr:,}"
    )

    if len(triples) < 30_000:
        log.warning(
            f"Only {len(triples):,} triples. "
            f"Consider relaxing RATING_COUNT_THRESHOLD / AVG_RATING_THRESHOLD."
        )

    # ── Label distribution diagnostics ────────────────────────────────────
    labels    = [t[2] for t in triples]
    bpr_zone  = sum(1 for l in labels if l < NUM_BPR)  / max(len(labels), 1) * 100
    sbert_zone= sum(1 for l in labels if l >= NUM_BPR) / max(len(labels), 1) * 100
    log.info(
        f"Label distribution (natural, no shuffle):\n"
        f"  mean={np.mean(labels):.2f}  std={np.std(labels):.2f}\n"
        f"  BPR zone   (pos 0–19)  : {bpr_zone:.1f}%\n"
        f"  SBERT zone (pos 20–39) : {sbert_zone:.1f}%"
    )

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(triples, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"Cache saved → {CACHE_FILE}")
    return triples


# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════
class BCDataset(Dataset):
    def __init__(self, triples: list):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        state_vec, _pool, label_idx = self.triples[idx]
        return (
            torch.tensor(state_vec, dtype=torch.float32),  # (389,)
            torch.tensor(label_idx, dtype=torch.long),     # scalar in [0, 39]
        )


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — GPU TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train_bc(triples: list, device: torch.device) -> None:
    log.info("Phase 2 — GPU training (BC-V4: canonical state, natural pool order)...")

    dataset = BCDataset(triples)
    loader  = DataLoader(
        dataset,
        batch_size = BATCH_SIZE,
        shuffle    = True,
        num_workers= NUM_WORKERS,
        pin_memory = (device.type == "cuda"),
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
        f"Target top-1  : 20–28% (canonical normalized state)"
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
                log.warning(f"  ⚠️  Epoch 1 acc {acc:.1f}% too high — check for leakage.")
            elif acc <= random_baseline_acc + 1.0:
                log.warning(f"  ⚠️  Epoch 1 acc {acc:.1f}% at random floor — state mismatch?")
            else:
                log.info(f"  ✓ Epoch 1 acc {acc:.1f}% — model is learning.")

        if avg_loss < best_loss:
            best_loss = avg_loss
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            log.info(f"  ✓ Best model → {CHECKPOINT_PATH}")

    log.info(
        f"Training complete.\n"
        f"  Best loss  : {best_loss:.4f}\n"
        f"  Checkpoint : {CHECKPOINT_PATH}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="BC-V4 pretraining for Kronos on ML-25M")
    parser.add_argument("--skip-phase1", action="store_true",
                        help="Skip preprocessing and load existing v4 cache.")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    train_df         = pd.read_csv(TRAIN_FILE)
    movie_embeddings = joblib.load(EMBEDDINGS_FILE)
    log.info(
        f"train_df        : {len(train_df):,} rows\n"
        f"movie_embeddings: {len(movie_embeddings):,} movies"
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
        triples = preprocess_and_cache(train_df, movie_embeddings)

    train_bc(triples, device)


if __name__ == "__main__":
    main()
