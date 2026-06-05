#!/usr/bin/env python3
"""
eval_training_curve.py — Evaluate model checkpoints across training to produce
training dynamics data for Fig 3.

For each model variant, loads checkpoints at episodes 1k, 2k, ..., 20k and
evaluates NDCG@10, Hit@10, ILD, α-NDCG, and Coverage on a fixed user sample.

Uses the SAME evaluation protocol as evaluate_kronos_all.py:
  - deterministic=True (greedy argmax)
  - Deduped 40-item candidate pool (BPR+SBERT)
  - Canonical state vector via state_to_vector()
  - Seed 42 for user sampling

Usage:
  python eval_training_curve.py --dataset ml25m
  python eval_training_curve.py --dataset ml25m --models kronos_full kronos_lambda025 pure_airl
  python eval_training_curve.py --dataset ml25m --num-users 200  # fast test run

Output: artifacts/training_curve.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm

sys.path.insert(0, os.getcwd())

from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
STATE_SIZE     = 389
EMBEDDING_DIM  = 384
HIDDEN_DIM     = 256
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
SEED           = 42

# ══════════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY — checkpoint directories and filename patterns
# ══════════════════════════════════════════════════════════════════════════════
MODEL_REGISTRY = {
    # ML-25M models
    "kronos_full": {
        "label": "Kronos Full",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_v2",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml25m",
    },
    "kronos_lambda025": {
        "label": "Kronos λ=0.25",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_lambda025",
        "pattern": "generator_kronos_lambda025_episode_{ep}.pth",
        "dataset": "ml25m",
    },
    "kronos_nocontext": {
        "label": "Kronos No-Context",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_ml25m_no_context",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml25m",
    },
    "pure_airl": {
        "label": "Pure AIRL",
        "type":  "bc",
        "dir":   "artifacts/models_act2_airl",
        "pattern": "generator_airl_episode_{ep}.pth",
        "dataset": "ml25m",
    },
    # ML-1M models
    "kronos_full_1m": {
        "label": "Kronos Full",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_ml1m",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml1m",
    },
    "kronos_lambda025_1m": {
        "label": "Kronos λ=0.25",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_ml1m_lambda025",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml1m",
    },
    "kronos_nocontext_1m": {
        "label": "Kronos No-Context",
        "type":  "kronos",
        "dir":   "artifacts/models_act3_kronos_ml1m_no_context",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml1m",
    },
    "pure_airl_1m": {
        "label": "Pure AIRL",
        "type":  "bc",
        "dir":   "artifacts/models_act2_airl_ml1m",
        "pattern": "generator_kronos_episode_{ep}.pth",
        "dataset": "ml1m",
    },
}

# Default models for each dataset
DEFAULT_MODELS = {
    "ml25m": ["kronos_full", "kronos_lambda025", "pure_airl"],
    "ml1m":  ["kronos_full_1m", "kronos_lambda025_1m", "pure_airl_1m"],
}

INPUT_DIM = STATE_SIZE + EMBEDDING_DIM


# ══════════════════════════════════════════════════════════════════════════════
# BC / PURE AIRL MODEL (LSTM architecture — matches run_significance_tests.py)
# ══════════════════════════════════════════════════════════════════════════════
class BCModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm         = nn.LSTM(INPUT_DIM, HIDDEN_DIM, batch_first=True)
        self.output_layer = nn.Linear(HIDDEN_DIM, NUM_CANDIDATES)

    def forward(self, state, candidates):
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1)
        out, _ = self.lstm(x)
        return self.output_layer(out[:, -1, :])


def remap_lstm_keys(sd):
    remap = {
        "lstm.weight_ih": "lstm.weight_ih_l0",
        "lstm.weight_hh": "lstm.weight_hh_l0",
        "lstm.bias_ih":   "lstm.bias_ih_l0",
        "lstm.bias_hh":   "lstm.bias_hh_l0",
    }
    return {remap.get(k, k): v for k, v in sd.items()}


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def ndcg_at_k(slate_ids, positives, k=10):
    dcg  = sum(1.0 / np.log2(i + 2) for i, mid in enumerate(slate_ids[:k]) if mid in positives)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


def ild_score(slate_ids, movie_embeddings):
    embs = []
    for mid in slate_ids:
        v = movie_embeddings.get(mid)
        if v is not None:
            arr = v if isinstance(v, np.ndarray) else np.array(v, dtype=np.float32)
            norm_val = np.linalg.norm(arr)
            if norm_val > 0:
                embs.append(arr / norm_val)
    if len(embs) < 2:
        return 0.0
    embs = np.array(embs, dtype=np.float32)
    sim  = embs @ embs.T
    n    = len(embs)
    return float(1.0 - (sim.sum() - n) / (n * (n - 1)))


def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives:
        return 0.0
    slate    = slate[:k]
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    dcg, seen_embs = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            item_emb  = get_emb(item)
            item_norm = np.linalg.norm(item_emb) + 1e-9
            if not seen_embs:
                novelty = 1.0
            else:
                sims    = [float(np.dot(item_emb, e) /
                           (item_norm * (np.linalg.norm(e) + 1e-9)))
                           for e in seen_embs]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)
            dcg += novelty / np.log2(rank + 2)
            seen_embs.append(item_emb)

    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# CANDIDATE POOL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all  = bpr_fn(uid, n=120)             or []
    sbert_c  = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            pool.append(mid)
        if len(pool) == NUM_CANDIDATES:
            break
    while len(pool) < NUM_CANDIDATES and pool:
        pool.append(pool[0])
    if not pool:
        pool = list(movie_embeddings.keys())[:NUM_CANDIDATES]

    def _get_emb(mid):
        v = movie_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    return pool, torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATE ONE CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_checkpoint(model, model_type, test_users, env, movie_embeddings,
                        bpr_fn, sbert_fn, user_to_pos, UserStateCls, device):
    ndcgs, hits, ilds, alpha_ndcgs, unique_items = [], [], [], [], set()

    for uid in test_users:
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            continue

        pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)
        cand_t = cand_embs.unsqueeze(0).to(device)

        so = UserStateCls(user_id=uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        state_t = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(device)

        with torch.no_grad():
            if model_type == "kronos":
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            else:
                # BC / Pure AIRL
                scores  = model(state_t, cand_t)[0]
                top_idx = scores.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]

        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        ilds.append(ild_score(slate, movie_embeddings))
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, movie_embeddings))
        unique_items.update(slate)

    catalog_size = len(movie_embeddings)
    return {
        "ndcg":       float(np.mean(ndcgs))       if ndcgs else 0.0,
        "hit_rate":   float(np.mean(hits))         if hits  else 0.0,
        "ild":        float(np.mean(ilds))         if ilds  else 0.0,
        "alpha_ndcg": float(np.mean(alpha_ndcgs))  if alpha_ndcgs else 0.0,
        "coverage":   len(unique_items) / catalog_size if catalog_size > 0 else 0.0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Evaluate training dynamics across checkpoints")
    parser.add_argument("--dataset",   type=str, default="ml25m", choices=["ml25m", "ml1m"])
    parser.add_argument("--models",    nargs="+", default=None,
                        help="Model keys from registry. Default: dataset-specific defaults.")
    parser.add_argument("--episodes",  nargs="+", type=int, default=None,
                        help="Checkpoint episodes to evaluate. Default: 1000,2000,...,20000")
    parser.add_argument("--num-users", type=int, default=500,
                        help="Number of eval users (default 500)")
    parser.add_argument("--device",    type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out",       type=str, default="artifacts/training_curve.csv")
    args = parser.parse_args()

    device = torch.device(args.device)
    episodes = args.episodes or list(range(1000, 21000, 1000))
    model_keys = args.models or DEFAULT_MODELS[args.dataset]

    # Validate model keys
    for key in model_keys:
        if key not in MODEL_REGISTRY:
            print(f"❌ Unknown model key: {key}")
            print(f"   Available: {list(MODEL_REGISTRY.keys())}")
            sys.exit(1)
        if MODEL_REGISTRY[key]["dataset"] != args.dataset:
            print(f"❌ Model '{key}' is for {MODEL_REGISTRY[key]['dataset']}, not {args.dataset}")
            sys.exit(1)

    # ── Seed ──────────────────────────────────────────────────────────────
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ── Load environment + embeddings ─────────────────────────────────────
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Device:  {device}")
    print(f"Models:  {[MODEL_REGISTRY[k]['label'] for k in model_keys]}")
    print(f"Episodes: {episodes}")
    print(f"Users:   {args.num_users}")

    if args.dataset == "ml25m":
        from src.environments.slate_env import SlateRecSimEnvironment, UserState
        from src.utils.candidate_generators import (
            get_precision_recommendations as bpr_fn,
            get_discovery_recommendations as sbert_fn,
            _load_sbert_model_and_embeddings as load_sbert,
        )
        env = SlateRecSimEnvironment()
        load_sbert()
        movie_emb_raw = joblib.load("artifacts/movie_embeddings.pkl")
        UserStateCls = UserState
    else:
        from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
        from src.utils.candidate_generators_ml1m import (
            get_precision_recommendations as bpr_fn,
            get_discovery_recommendations as sbert_fn,
            _load_sbert_model_and_embeddings as load_sbert,
        )
        env = SlateRecSimEnvironmentML1M()
        load_sbert()
        movie_emb_raw = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
        UserStateCls = UserState

    movie_emb = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in movie_emb_raw.items()
    }

    pos = (
        env.test_df[env.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # ── Fixed user sample (same seed, reproducible) ───────────────────────
    rng = np.random.default_rng(seed=SEED)
    test_users = rng.choice(
        env.valid_user_ids,
        size=min(args.num_users, len(env.valid_user_ids)),
        replace=False,
    ).tolist()

    print(f"Catalog: {len(movie_emb):,} items")
    print(f"Eval users sampled: {len(test_users)}")

    # ── Sweep checkpoints ─────────────────────────────────────────────────
    all_rows = []

    for model_key in model_keys:
        cfg = MODEL_REGISTRY[model_key]
        print(f"\n{'='*60}")
        print(f"  {cfg['label']}  ({cfg['dir']})")
        print(f"{'='*60}")

        for ep in episodes:
            ckpt = os.path.join(cfg["dir"], cfg["pattern"].format(ep=ep))
            if not os.path.exists(ckpt):
                print(f"  ep {ep:>6} | ⚠️  MISSING: {ckpt}")
                continue

            # Load model
            if cfg["type"] == "kronos":
                model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
                sd = torch.load(ckpt, map_location=device, weights_only=True)
            else:
                model = BCModel().to(device)
                sd = remap_lstm_keys(torch.load(ckpt, map_location=device, weights_only=True))
            model.load_state_dict(sd)
            model.eval()

            # Evaluate
            metrics = evaluate_checkpoint(
                model, cfg["type"], test_users, env, movie_emb,
                bpr_fn, sbert_fn, pos, UserStateCls, device,
            )

            row = {
                "dataset":    args.dataset.upper().replace("ML", "ML-"),
                "model":      cfg["label"],
                "model_key":  model_key,
                "episode":    ep,
                **metrics,
            }
            all_rows.append(row)

            print(
                f"  ep {ep:>6} | "
                f"NDCG={metrics['ndcg']:.4f}  "
                f"Hit={metrics['hit_rate']:.4f}  "
                f"ILD={metrics['ild']:.4f}  "
                f"α-NDCG={metrics['alpha_ndcg']:.4f}  "
                f"Cov={metrics['coverage']*100:.2f}%"
            )

    # ── Save ──────────────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\n✅ Saved {len(df)} rows → {args.out}")

    # Quick summary — last checkpoint per model
    last_ep = df["episode"].max()
    print(f"\n{'='*60}")
    print(f"  SUMMARY (ep {last_ep})")
    print(f"{'='*60}")
    last_rows = df[df["episode"] == last_ep]
    if not last_rows.empty:
        for _, r in last_rows.iterrows():
            print(
                f"  {r['model']:<25} "
                f"NDCG={r['ndcg']:.4f}  "
                f"ILD={r['ild']:.4f}  "
                f"Cov={r['coverage']*100:.2f}%"
            )


if __name__ == "__main__":
    main()
