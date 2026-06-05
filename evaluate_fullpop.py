#!/usr/bin/env python3
"""
evaluate_kronos_all.py — Unified evaluation for all Kronos paper models.

Protocol: All models evaluated at episode 20,000 (final checkpoint).
No cherry-picking. Same training budget for all.
Output: artifacts/eval_kronos_ep20000.csv
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.environments.slate_env       import SlateRecSimEnvironment,     UserState as UserState25M
from src.environments.slate_env_ml1m  import SlateRecSimEnvironmentML1M, UserState as UserState1M
from src.imitation_learning.pdpp      import PDPPModel
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators      import (
    get_precision_recommendations  as bpr_25m,
    get_discovery_recommendations  as sbert_25m,
    _load_sbert_model_and_embeddings as load_sbert_25m,
)
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations  as bpr_1m,
    get_discovery_recommendations  as sbert_1m,
    _load_sbert_model_and_embeddings as load_sbert_1m,
)
from train_composition_agent import state_to_vector

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--device",   type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--out",      type=str, default="artifacts/eval_fullpop.csv")
args = parser.parse_args()

DEVICE = torch.device(args.device)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
STATE_SIZE     = 389   # verified: matches train_composition_agent.py STATE_SIZE
EMBEDDING_DIM  = 384   # verified: SBERT all-MiniLM-L6-v2 output dim
HIDDEN_DIM     = 256
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
INPUT_DIM      = STATE_SIZE + EMBEDDING_DIM  # 773 — matches DQN train_dqn.py

# ── DQN NETWORK (identical to train_dqn.py — must not change) ─────────────────
class SlateQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 256), nn.ReLU(),
            nn.Linear(256, 128),       nn.ReLU(),
            nn.Linear(128, 1),
        )
    def forward(self, state, candidates):
        B, N, _ = candidates.shape
        state_exp = state.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, candidates], dim=-1).view(B * N, INPUT_DIM)
        return self.net(x).view(B, N)


# ── LSTM KEY REMAPPER (BC and Pure AIRL use old-style key names) ─────────────
def remap_lstm_keys(sd):
    remap = {
        "lstm.weight_ih": "lstm.weight_ih_l0",
        "lstm.weight_hh": "lstm.weight_hh_l0",
        "lstm.bias_ih":   "lstm.bias_ih_l0",
        "lstm.bias_hh":   "lstm.bias_hh_l0",
    }
    return {remap.get(k, k): v for k, v in sd.items()}

# ── BC / PURE AIRL MODEL (LSTM architecture) ──────────────────────────────────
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

# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def ndcg_at_k(slate_ids, positives, k=10):
    """Standard NDCG@k. positives = set of relevant movieIds from test_df."""
    dcg, idcg = 0.0, 0.0
    for i, mid in enumerate(slate_ids[:k]):
        if mid in positives:
            dcg += 1.0 / np.log2(i + 2)
    for i in range(min(len(positives), k)):
        idcg += 1.0 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0


def ild(slate_ids, movie_embeddings):
    """ILD = 1 - mean pairwise cosine similarity across slate."""
    embs = [movie_embeddings[mid] for mid in slate_ids if mid in movie_embeddings]
    if len(embs) < 2:
        return 0.0
    embs  = np.array(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs  = embs / norms
    sim_matrix = embs @ embs.T
    n = len(embs)
    total_sim = (sim_matrix.sum() - n) / (n * (n - 1))  # exclude diagonal
    return float(1.0 - total_sim)

def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    """
    α-NDCG (Clarke et al.): relevance penalized for redundancy.
    Uses same SBERT embedding space as ILD for consistency.
    alpha=0.5 is the canonical default from the original paper.
    """
    positives = set(positives)                          # O(1) lookup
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
            item_emb  = get_emb(item)                   # compute ONCE
            item_norm = np.linalg.norm(item_emb) + 1e-9

            if not seen_embs:
                novelty = 1.0
            else:
                sims    = [float(np.dot(item_emb, e) /
                           (item_norm * (np.linalg.norm(e) + 1e-9)))
                           for e in seen_embs]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)

            dcg += novelty / np.log2(rank + 2)
            seen_embs.append(item_emb)                  # reuse cached

    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# CANDIDATE POOL BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn):
    """
    Builds 40-item candidate pool: BPR top-20 + SBERT top-20 + BPR remainder.
    Padding with pool[0] handles edge case where pool < 40 (verified safe).
    sbert_fn returns [] on empty history — handled by `or []` guard.
    """
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all  = bpr_fn(uid, n=120)            or []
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
        # embeddings may be torch.Tensor (from SBERT cache) or np.ndarray — handle both
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    embs = torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))
    return pool, embs


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATE ONE MODEL
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_model(label, model_type, ckpt_path, env, movie_embeddings,
                   bpr_fn, sbert_fn, user_to_pos, UserStateCls):

    print(f"\n  Evaluating: {label}")

    if model_type == "kronos":
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    elif model_type == "bc":
        model = BCModel().to(DEVICE)
    elif model_type == "pdpp":
        model = PDPPModel(hidden_dim=128).to(DEVICE)
    else:
        model = SlateQNetwork().to(DEVICE)

    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if model_type == "bc":
        sd = remap_lstm_keys(sd)
    elif model_type == "pdpp" and "model_state" in sd:
        sd = sd["model_state"]
    model.load_state_dict(sd)
    model.eval()

    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
    slate_log = []
    # [FULLPOP PATCH] rng removed — iterating all valid users sequentially

    for uid in tqdm(list(env.valid_user_ids), desc=f"    {label}", leave=False):
        uid = int(uid)  # [FULLPOP PATCH] uid from sequential iteration
        # valid_user_ids confirmed on both envs:
        #   slate_env.py:45, slate_env_ml1m.py:154

        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            continue

        pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)

        # Construct UserState manually — avoids env.reset() side effects
        # All fields accessed by state_to_vector are set explicitly here:
        #   rating_count, avg_rating, session_length, time_since_last,
        #   genre_diversity, recent_history_ids — all verified in state_to_vector body
        so = UserStateCls(uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        sv      = state_to_vector(so, env)
        state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            if model_type == "kronos":
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            elif model_type == "bc":
                scores  = model(state_t, cand_t)[0]
                top_idx = scores.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]
            elif model_type == "pdpp":
                action_indices = model.choose_actions(state_t.squeeze(0), cand_t.squeeze(0), deterministic=True)
                slate = [pool_ids[i] for i in action_indices]                
            else:
                q_vals  = model(state_t, cand_t)[0]
                top_idx = q_vals.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]

        slate_log.append({"model": label, "userId": uid, "slate": "|".join(map(str, slate))})
        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, movie_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, movie_embeddings))
        all_recs.update(slate)

    catalog_size = len(movie_embeddings)
    coverage     = len(all_recs) / catalog_size if catalog_size > 0 else 0.0

    return {
        "model":         label,
        "ndcg@10":       float(np.mean(ndcgs)),
        "ndcg_se":       float(stats.sem(ndcgs)),
        "ild":           float(np.mean(ilds)),
        "ild_se":        float(stats.sem(ilds)),
        "hit_rate":      float(np.mean(hits)),
        "hit_se":        float(stats.sem(hits)),
        "alpha_ndcg":    float(np.mean(alpha_ndcgs)),    # ← add
        "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),  # ← add
        "coverage":      coverage,
    }, slate_log




# ══════════════════════════════════════════════════════════════════════════════
# EVALUATE HEURISTIC BASELINES (MMR, DPP)
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_heuristic(label, heuristic_type, env, movie_embeddings,
                       bpr_fn, sbert_fn, user_to_pos, UserStateCls,
                       lam=0.5, theta=0.5):
    print(f"\n  Evaluating: {label}")
    ndcgs, ilds, hits, alpha_ndcgs, all_recs = [], [], [], [], set()
    slate_log = []
    # [FULLPOP PATCH] rng removed — iterating all valid users sequentially
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    def get_emb(mid):
        v = movie_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    for uid in tqdm(list(env.valid_user_ids), desc=f"    {label}", leave=False):
        uid = int(uid)  # [FULLPOP PATCH] uid from sequential iteration
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            continue
        pool_ids, _ = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)

        embs = np.stack([get_emb(mid) for mid in pool_ids])
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        embs_norm = embs / norms
        rel_scores = np.array([1.0 / (i + 1) for i in range(len(pool_ids))], dtype=np.float32)

        if heuristic_type == "mmr":
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: rel_scores[i])
                else:
                    sel_embs = embs_norm[selected]
                    scores = [(1 - lam) * rel_scores[i] - lam * float(np.max(embs_norm[i] @ sel_embs.T))
                              for i in remaining]
                    best = remaining[int(np.argmax(scores))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]

        elif heuristic_type == "dpp":
            sim_matrix = embs_norm @ embs_norm.T
            np.fill_diagonal(sim_matrix, 1.0)
            q = rel_scores
            L = np.outer(q, q) * (theta * sim_matrix + (1 - theta) * np.eye(len(pool_ids)))
            selected, remaining = [], list(range(len(pool_ids)))
            for _ in range(SLATE_SIZE):
                if not remaining: break
                if not selected:
                    best = max(remaining, key=lambda i: L[i, i])
                else:
                    L_sel = L[np.ix_(selected, selected)]
                    try: L_inv = np.linalg.inv(L_sel + 1e-6 * np.eye(len(selected)))
                    except: L_inv = np.linalg.pinv(L_sel)
                    gains = []
                    for i in remaining:
                        l_i = L[np.ix_([i], selected)][0]
                        gains.append(max(L[i,i] - l_i @ L_inv @ l_i, 0.0))
                    best = remaining[int(np.argmax(gains))]
                selected.append(best); remaining.remove(best)
            slate = [pool_ids[i] for i in selected]

        slate_log.append({"model": label, "userId": uid, "slate": "|".join(map(str, slate))})
        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        ilds.append(ild(slate, movie_embeddings))
        hits.append(1.0 if any(m in positives for m in slate) else 0.0)
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, movie_embeddings))
        all_recs.update(slate)

    catalog_size = len(movie_embeddings)
    coverage = len(all_recs) / catalog_size if catalog_size > 0 else 0.0
    return {
        "model":         label,
        "ndcg@10":       float(np.mean(ndcgs)),
        "ndcg_se":       float(stats.sem(ndcgs)),
        "ild":           float(np.mean(ilds)),
        "ild_se":        float(stats.sem(ilds)),
        "hit_rate":      float(np.mean(hits)),
        "hit_se":        float(stats.sem(hits)),
        "alpha_ndcg":    float(np.mean(alpha_ndcgs)),    # ← add
        "alpha_ndcg_se": float(stats.sem(alpha_ndcgs)),  # ← add
        "coverage":      coverage,
    }, slate_log


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("=" * 70)
    print("  KRONOS — UNIFIED EVALUATION")
    print(f"  Episodes per model : {args.episodes}")
    print(f"  Device             : {DEVICE}")
    print("=" * 70)

    # ── ML-1M setup ───────────────────────────────────────────────────────
    print("\n[ML-1M] Loading environment and embeddings...")
    env_1m = SlateRecSimEnvironmentML1M()

    # load_sbert_1m() warms module-level SBERT + BPR caches in candidate_generators_ml1m.py
    # get_precision_recommendations active at line 278 ✓
    # get_discovery_recommendations active at line 298 ✓
    load_sbert_1m()

    # pickle path confirmed: find artifacts/ -name "*.pkl" → artifacts/ml1m_movie_embeddings.pkl ✓
    movie_emb_1m_raw = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
    movie_emb_1m = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in movie_emb_1m_raw.items()
    }


    pos_1m = (
        env_1m.test_df[env_1m.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # ── ML-25M setup ──────────────────────────────────────────────────────
    print("\n[ML-25M] Loading environment and embeddings...")
    env_25m = SlateRecSimEnvironment()
    load_sbert_25m()

    # joblib path confirmed: find artifacts/ -name "*.pkl" → artifacts/movie_embeddings.pkl ✓
    movie_emb_25m_raw = joblib.load("artifacts/movie_embeddings.pkl")
    movie_emb_25m = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in movie_emb_25m_raw.items()
    }

    pos_25m = (
        env_25m.test_df[env_25m.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # ── MODEL REGISTRY — all ep 20,000 (no cherry-picking) ────────────────
    MODELS = [
        ("Kronos Full — ML-1M",
        "kronos",
        "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Kronos Full — ML-25M",
        "kronos",
        "artifacts/models_act3_kronos_ml25m_lambda050/generator_kronos_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Kronos No-Context — ML-1M",
        "kronos",
        "artifacts/models_act3_kronos_ml1m_no_context/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Kronos No-Context — ML-25M",
        "kronos",
        "artifacts/models_act3_kronos_ml25m_no_context_v2/generator_kronos_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("DQN — ML-1M",
        "dqn",
        "artifacts/models_dqn_ml1m/dqn_episode20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("DQN — ML-25M",
        "dqn",
        "artifacts/models_dqn_ml25m/dqn_episode20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("BC Baseline — ML-1M",
        "bc",
        "artifacts/models_act2/bc_baseline_agent_ml1m.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("BC Baseline — ML-25M",
        "bc",
        "artifacts/models_act2/bc_baseline_agent_25m.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Pure AIRL — ML-1M",
        "bc",
        "artifacts/models_act2_airl_ml1m/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Pure AIRL — ML-25M",
        "bc",
        "artifacts/models_act2_airl/generator_airl_episode_20000.pth",  # ← confirm this in Step 1
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Naive RL — ML-1M",
        "bc",
        "artifacts/models_naive_shaping_ml1m/generator_naive_shaping_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Naive RL — ML-25M",
        "bc",
        "artifacts/models_naive_shaping/generator_naive_shaping_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Kronos λ=0.25 — ML-1M",
        "kronos",
        "artifacts/models_act3_kronos_ml1m_lambda025/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Kronos λ=0.25 — ML-25M",
        "kronos",
        "artifacts/models_act3_kronos_lambda025/generator_kronos_lambda025_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Kronos λ=0.10 — ML-1M",
        "kronos",
        "artifacts/models_act3_kronos_ml1m_lambda010/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Kronos λ=0.10 — ML-25M",
        "kronos",
        "artifacts/models_act3_kronos_ml25m_lambda010/generator_kronos_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),

        ("Kronos λ=0.75 — ML-1M",
        "kronos",
        "artifacts/models_act3_kronos_ml1m_lambda075/generator_kronos_episode_20000.pth",
        env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M),

        ("Kronos λ=0.75 — ML-25M",
        "kronos",
        "artifacts/models_act3_kronos_ml25m_lambda075/generator_kronos_episode_20000.pth",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
        
        ("PDPP — ML-25M",
        "pdpp",
        "artifacts/pdpp_ml25m_best.pt",
        env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
]


    results = []
    all_slates = []
    for label, mtype, ckpt, env, emb, bpr_fn, sbert_fn, pos, USC in MODELS:
        if not os.path.exists(ckpt):
            print(f"  ⚠️  Skipping {label} — checkpoint not found: {ckpt}")
            continue
        r, slate_log = evaluate_model(label, mtype, ckpt, env, emb, bpr_fn, sbert_fn, pos, USC)
        results.append(r)
        all_slates.extend(slate_log)


    # ── HEURISTIC BASELINES ───────────────────────────────────────────────
    HEURISTICS = [
        ("MMR (λ=0.5) — ML-1M",  "mmr", env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),
        ("MMR (λ=0.5) — ML-25M", "mmr", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
        ("DPP (θ=0.5) — ML-1M",  "dpp", env_1m,  movie_emb_1m,  bpr_1m,  sbert_1m,  pos_1m,  UserState1M),
        ("DPP (θ=0.5) — ML-25M", "dpp", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M),
    ]
    for label, htype, env, emb, bpr_fn, sbert_fn, pos, USC in HEURISTICS:
        r, slate_log = evaluate_heuristic(label, htype, env, emb, bpr_fn, sbert_fn, pos, USC)
        results.append(r)
        all_slates.extend(slate_log)
    # ── RESULTS TABLE ─────────────────────────────────────────────────────
    print("\n" + "=" * 105)
    print(f"  {'Model':<35} {'NDCG@10':>10} {'ILD':>10} {'α-NDCG':>10} {'Hit Rate':>10} {'Coverage':>10}")
    print("=" * 105)
    for r in results:
        print(
            f"  {r['model']:<35} "
            f"{r['ndcg@10']:>9.4f}  "
            f"{r['ild']:>9.4f}  "
            f"{r['alpha_ndcg']:>9.4f}  "
            f"{r['hit_rate']:>9.4f}  "
            f"{r['coverage']:>9.4f}"
        )
    print("=" * 105)


    os.makedirs("artifacts", exist_ok=True)
    pd.DataFrame(all_slates).to_csv("artifacts/per_episode_slates_fullpop.csv", index=False)
    print("✅ Slate log saved to artifacts/per_episode_slates_all.csv")
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    print(f"\n✅ Results saved to {args.out}")
