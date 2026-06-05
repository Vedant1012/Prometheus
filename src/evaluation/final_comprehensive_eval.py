# """
# src/evaluation/final_comprehensive_eval.py

# Fixed version — all 5 bugs from audit corrected:
#   1. BC checkpoint path fixed (_25m suffix)
#   2. avg_rating set correctly in state construction
#   3. state_to_vector used with all fields populated
#   4. Pool construction deduplicates (mirrors BC training exactly)
#   5. NDCG@10 added
#   6. Seeded random user sampling from valid_user_ids
# """

# import torch
# import sys
# import os
# import random
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# from sklearn.metrics.pairwise import cosine_similarity

# sys.path.append(os.getcwd())

# from src.environments.slate_env import SlateRecSimEnvironment, UserState
# from src.imitation_learning.generator import SlateGenerator
# from train_composition_agent import state_to_vector
# from src.utils.candidate_generators import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
#     _load_sbert_model_and_embeddings,
# )

# # ══════════════════════════════════════════════════════════════════════════════
# # CONFIG
# # ══════════════════════════════════════════════════════════════════════════════
# NUM_TEST_USERS = 1000
# NUM_CANDIDATES = 40
# STATE_SIZE     = 389
# EMBEDDING_DIM  = 384
# HIDDEN_DIM     = 256
# SEED           = 42
# DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# PATHS = {
#     "BC Baseline"          : "artifacts/models_act2/bc_baseline_agent_25m.pth",
#     "Kronos (Ours)"        : "artifacts/models_act3_kronos/generator_kronos_episode_18000.pth",  # ← CHANGED
#     "Pure AIRL (Lambda=0)" : "artifacts/models_ablation_lambda0/generator_kronos_episode_10000.pth",
#     "Naive RL (R_env+λILD)": "artifacts/models_naive_shaping/generator_naive_shaping_episode_20000.pth",
# }


# # ══════════════════════════════════════════════════════════════════════════════
# # METRICS
# # ══════════════════════════════════════════════════════════════════════════════
# def calculate_ild(slate_embeddings: np.ndarray) -> float:
#     """Intra-List Diversity: 1 - mean pairwise cosine similarity."""
#     if len(slate_embeddings) < 2:
#         return 0.0
#     sim_matrix = cosine_similarity(slate_embeddings)
#     upper_tri  = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
#     return float(1.0 - np.mean(upper_tri))


# def calculate_ndcg(recommended_ids: list, positives: set, k: int = 10) -> float:
#     """NDCG@K for a single user."""
#     dcg, idcg = 0.0, 0.0
#     for i, mid in enumerate(recommended_ids[:k]):
#         if mid in positives:
#             dcg += 1.0 / np.log2(i + 2)
#     for i in range(min(len(positives), k)):
#         idcg += 1.0 / np.log2(i + 2)
#     return dcg / idcg if idcg > 0 else 0.0


# def mmr_rerank(
#     cand_embs: np.ndarray,
#     cand_ids: list,
#     user_profile: np.ndarray,
#     lambda_val: float = 0.5,
#     k: int = 10,
# ) -> tuple:
#     """Standard MMR: λ·Sim(item, user) - (1-λ)·MaxSim(item, selected)."""
#     selected_indices  = []
#     candidate_indices = list(range(len(cand_ids)))
#     sims_to_user      = cosine_similarity(cand_embs, user_profile).flatten()

#     for _ in range(min(k, len(cand_ids))):
#         best_score, best_idx = -float("inf"), -1
#         for i in candidate_indices:
#             if i in selected_indices:
#                 continue
#             rel = sims_to_user[i]
#             if not selected_indices:
#                 div = 0.0
#             else:
#                 div = float(np.max(cosine_similarity(
#                     cand_embs[i].reshape(1, -1), cand_embs[selected_indices]
#                 )))
#             score = lambda_val * rel - (1.0 - lambda_val) * div
#             if score > best_score:
#                 best_score, best_idx = score, i
#         if best_idx != -1:
#             selected_indices.append(best_idx)

#     return (
#         [cand_ids[i]  for i in selected_indices],
#         [cand_embs[i] for i in selected_indices],
#     )


# # ══════════════════════════════════════════════════════════════════════════════
# # MAIN EVALUATION
# # ══════════════════════════════════════════════════════════════════════════════
# def run_eval():
#     print("Loading environment & SBERT...")
#     env = SlateRecSimEnvironment()
#     _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

#     # ── Seeded random sample from valid users (not first-N by CSV order) ──
#     rng        = np.random.default_rng(seed=SEED)
#     all_valid  = env.valid_user_ids
#     test_users = rng.choice(
#         all_valid,
#         size    = min(NUM_TEST_USERS, len(all_valid)),
#         replace = False,
#     ).tolist()

#     catalog_size = len(env.train_df["movieId"].unique())
#     print(f"Catalog size   : {catalog_size:,}")
#     print(f"Eval users     : {len(test_users):,}")
#     print(f"Device         : {DEVICE}")

#     # ── Ground-truth positives from held-out test set (rating >= 4) ───────
#     pos_df = env.test_df[env.test_df["rating"] >= 4.0]
#     user_to_positives = (
#         pos_df.groupby("userId")["movieId"]
#         .apply(lambda x: set(x.tolist()))
#         .to_dict()
#     )

#     zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
#     results  = []

#     # ══════════════════════════════════════════════════════════════════════
#     def eval_condition(name, agent=None, use_mmr=False, mmr_lambda=0.5):

#         total_rel, total_div  = [], []
#         total_hit10, total_ndcg = [], []
#         unique_items = set()

#         for uid in tqdm(test_users, desc=f"Evaluating {name}"):

#             # 1. User history — sorted chronologically
#             user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
#             user_hist = user_data["movieId"].tolist()
#             if not user_hist:
#                 continue

#             # 2. User profile embedding (for MMR relevance + Relevance metric)
#             hist_embs = [
#                 sbert_map[m].numpy() for m in user_hist if m in sbert_map
#             ]
#             if not hist_embs:
#                 continue
#             user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

#             # 3. Candidate pool — deduped, natural BPR+SBERT order
#             #    Mirrors build_training_pool() in BC training exactly.
#             bpr_all     = get_precision_recommendations(uid, n=120) or []
#             bpr_primary = bpr_all[:20]
#             bpr_padding = bpr_all[20:]
#             sbert_cands = get_discovery_recommendations(
#                 user_hist[-5:], n=20
#             ) or []

#             seen, raw_pool = set(), []
#             for mid in bpr_primary + sbert_cands + bpr_padding:
#                 if mid not in seen:
#                     seen.add(mid)
#                     raw_pool.append(mid)
#                 if len(raw_pool) == NUM_CANDIDATES:
#                     break
#             while len(raw_pool) < NUM_CANDIDATES and len(raw_pool) > 0:
#                 raw_pool.append(random.choice(raw_pool))
#             if not raw_pool:
#                 continue

#             # 4. Embeddings — zero-vec for missing (keeps 40-slot alignment)
#             cand_embs_np = np.array([
#                 sbert_map[mid].numpy() if mid in sbert_map else zero_vec
#                 for mid in raw_pool
#             ])  # (40, 384)

#             # 5. Selection
#             final_ids, final_embs = [], []

#             if use_mmr:
#                 final_ids, final_embs = mmr_rerank(
#                     cand_embs_np, raw_pool, user_profile,
#                     lambda_val=mmr_lambda, k=10,
#                 )
#                 final_embs = [e if isinstance(e, np.ndarray) else np.array(e)
#                               for e in final_embs]
#             else:
#                 # ── Canonical state vector (matches all trained agents) ───
#                 state_obj                   = UserState(user_id=uid)
#                 state_obj.rating_count      = len(user_hist)
#                 state_obj.avg_rating        = float(user_data["rating"].mean())
#                 state_obj.session_length    = 0
#                 state_obj.time_since_last   = 0.0
#                 state_obj.genre_diversity   = 0.0
#                 state_obj.recent_history_ids = user_hist[-5:]

#                 state_vec    = state_to_vector(state_obj, env)   # (389,)
#                 state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
#                 cand_tensor  = torch.FloatTensor(cand_embs_np).unsqueeze(0).to(DEVICE)

#                 with torch.no_grad():
#                     action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
#                 indices = action_indices[0].cpu().numpy()

#                 for idx in indices:
#                     if idx < len(raw_pool):
#                         final_ids.append(raw_pool[idx])
#                         final_embs.append(cand_embs_np[idx])

#             if not final_embs:
#                 continue

#             slate_matrix = np.array(final_embs)   # (K, 384)

#             # 6. Metrics
#             positives = user_to_positives.get(uid, set())

#             rel  = float(np.mean(cosine_similarity(slate_matrix, user_profile)))
#             div  = calculate_ild(slate_matrix)
#             hit  = 1.0 if any(mid in positives for mid in final_ids) else 0.0
#             ndcg = calculate_ndcg(final_ids, positives, k=10)

#             total_rel.append(rel)
#             total_div.append(div)
#             total_hit10.append(hit)
#             total_ndcg.append(ndcg)
#             unique_items.update(final_ids)

#         if not total_rel:
#             return {
#                 "Model": name, "Relevance": 0.0, "ILD": 0.0,
#                 "Hit@10": 0.0, "NDCG@10": 0.0,
#                 "Coverage (%)": 0.0, "Unique Items": 0,
#             }

#         return {
#             "Model"       : name,
#             "Relevance"   : round(float(np.mean(total_rel)),   4),
#             "ILD"         : round(float(np.mean(total_div)),   4),
#             "Hit@10"      : round(float(np.mean(total_hit10)), 4),
#             "NDCG@10"     : round(float(np.mean(total_ndcg)),  4),
#             "Coverage (%)" : round(len(unique_items) / catalog_size * 100.0, 4),
#             "Unique Items": len(unique_items),
#         }
#     # ══════════════════════════════════════════════════════════════════════

#     # ── Learned agents ────────────────────────────────────────────────────
#     for name, path in PATHS.items():
#         if not os.path.exists(path):
#             print(f"  ⚠️  Skipping {name}  (not found: {path})")
#             continue

#         agent = SlateGenerator(
#             STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#         ).to(DEVICE)
#         agent.load_state_dict(torch.load(path, map_location=DEVICE))
#         agent.eval()
#         results.append(eval_condition(name, agent=agent))

#         # MMR sweeps run once, after BC (no agent needed)
#         if name == "BC Baseline":
#             for lam in [0.3, 0.5, 0.7]:
#                 results.append(eval_condition(
#                     f"MMR (λ={lam:.1f})",
#                     use_mmr=True, mmr_lambda=lam,
#                 ))

#     # ── Output ────────────────────────────────────────────────────────────
#     df = pd.DataFrame(results)[[
#         "Model", "Hit@10", "NDCG@10", "ILD",
#         "Coverage (%)", "Unique Items", "Relevance",
#     ]]

#     print("\n" + "=" * 70)
#     print("FINAL RESULTS TABLE — MovieLens-25M")
#     print("=" * 70)
#     print(df.to_string(index=False, float_format="%.4f"))
#     print("=" * 70)

#     os.makedirs("submission_package", exist_ok=True)
#     out_path = "submission_package/final_comprehensive_metrics_25m.csv"
#     df.to_csv(out_path, index=False)
#     print(f"\nSaved → {out_path}")


# if __name__ == "__main__":
#     run_eval()



#!/usr/bin/env python3
"""
src/evaluation/final_comprehensive_eval.py

V3 — Final production eval script.

Changes vs V2:
  1. deterministic=True in all agent choose_actions() calls
  2. weights_only=True in torch.load — PyTorch 2.6 compatible
  3. Full seed block (random, numpy, torch, cuda) — reproducible user sample
  4. Coverage denominator uses full catalog (train + test union)
  5. SBERT embedding dim assertion — catches source mismatch at startup
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
NUM_TEST_USERS = 5553
NUM_CANDIDATES = 40
STATE_SIZE     = 389
EMBEDDING_DIM  = 384
HIDDEN_DIM     = 256
SEED           = 42
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATHS = {
    "BC Baseline"              : "artifacts/models_act2/bc_baseline_agent_25m.pth",
    "Kronos (Ours)"            : "artifacts/models_act3_kronos/generator_kronos_episode_12000.pth",
    "Kronos-AIRL (true log_π)" : "artifacts/models_act3_kronos_v2/generator_kronos_episode_4000.pth",
    "Pure AIRL (Lambda=0)"     : "artifacts/models_ablation_lambda0/generator_kronos_episode_10000.pth",
    "Naive RL (R_env+λILD)"    : "artifacts/models_naive_shaping/generator_naive_shaping_episode_10000.pth",
}


# ══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY — full seed block
# random: mmr_rerank tie-breaking; numpy/torch: any stochastic ops
# ══════════════════════════════════════════════════════════════════════════════
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def calculate_ild(slate_embeddings: np.ndarray) -> float:
    if len(slate_embeddings) < 2:
        return 0.0
    sim_matrix = cosine_similarity(slate_embeddings)
    upper_tri  = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
    return float(1.0 - np.mean(upper_tri))


def calculate_ndcg(recommended_ids: list, positives: set, k: int = 10) -> float:
    dcg  = sum(
        1.0 / np.log2(i + 2)
        for i, mid in enumerate(recommended_ids[:k])
        if mid in positives
    )
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


def mmr_rerank(cand_embs, cand_ids, user_profile, lambda_val=0.5, k=10):
    selected_indices  = []
    candidate_indices = list(range(len(cand_ids)))
    sims_to_user      = cosine_similarity(cand_embs, user_profile).flatten()

    for _ in range(min(k, len(cand_ids))):
        best_score, best_idx = -float("inf"), -1
        for i in candidate_indices:
            if i in selected_indices:
                continue
            rel = sims_to_user[i]
            div = (
                0.0 if not selected_indices
                else float(np.max(cosine_similarity(
                    cand_embs[i].reshape(1, -1), cand_embs[selected_indices]
                )))
            )
            score = lambda_val * rel - (1.0 - lambda_val) * div
            if score > best_score:
                best_score, best_idx = score, i
        if best_idx != -1:
            selected_indices.append(best_idx)

    return (
        [cand_ids[i]  for i in selected_indices],
        [cand_embs[i] for i in selected_indices],
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
def run_eval():
    print("Loading environment & SBERT...")
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

    # ── Embedding source sanity check ─────────────────────────────────────
    sample_mid = next(iter(sbert_map))
    assert sbert_map[sample_mid].shape[0] == EMBEDDING_DIM, (
        f"SBERT embedding dim mismatch: expected {EMBEDDING_DIM}, "
        f"got {sbert_map[sample_mid].shape[0]}"
    )
    print(f"✅ SBERT embedding dim confirmed: {EMBEDDING_DIM}")

    # ── Full catalog size — train ∪ test ──────────────────────────────────
    # Using union ensures coverage % is not inflated by excluding test-only movies
    catalog_size = len(
        pd.concat([env.train_df, env.test_df])["movieId"].unique()
    )

    # ── Seeded user sample — reproducible across machines ─────────────────
    rng        = np.random.default_rng(seed=SEED)
    test_users = rng.choice(
        env.valid_user_ids,
        size    = min(NUM_TEST_USERS, len(env.valid_user_ids)),
        replace = False,
    ).tolist()

    print(f"Catalog size   : {catalog_size:,}")
    print(f"Eval users     : {len(test_users):,}")
    print(f"Device         : {DEVICE}")

    pos_df = env.test_df[env.test_df["rating"] >= 4.0]
    user_to_positives = (
        pos_df.groupby("userId")["movieId"]
        .apply(lambda x: set(x.tolist()))
        .to_dict()
    )

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    results  = []

    # ══════════════════════════════════════════════════════════════════════
    def eval_condition(name, agent=None, use_mmr=False, mmr_lambda=0.5):

        total_rel, total_div    = [], []
        total_hit10, total_ndcg = [], []
        unique_items            = set()

        for uid in tqdm(test_users, desc=f"Evaluating {name}"):

            user_data = env.train_df[
                env.train_df["userId"] == uid
            ].sort_values("timestamp")
            user_hist = user_data["movieId"].tolist()
            if not user_hist:
                continue

            hist_embs = [
                sbert_map[m].numpy() for m in user_hist if m in sbert_map
            ]
            if not hist_embs:
                continue
            user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

            # ── Deduped candidate pool ────────────────────────────────────
            bpr_all     = get_precision_recommendations(uid, n=120) or []
            bpr_primary = bpr_all[:20]
            bpr_padding = bpr_all[20:]
            sbert_cands = get_discovery_recommendations(
                user_hist[-5:], n=20
            ) or []

            seen, raw_pool = set(), []
            for mid in bpr_primary + sbert_cands + bpr_padding:
                if mid not in seen:
                    seen.add(mid)
                    raw_pool.append(mid)
                if len(raw_pool) == NUM_CANDIDATES:
                    break
            while len(raw_pool) < NUM_CANDIDATES and len(raw_pool) > 0:
                raw_pool.append(raw_pool[0])
            if not raw_pool:
                continue

            cand_embs_np = np.array([
                sbert_map[mid].numpy() if mid in sbert_map else zero_vec
                for mid in raw_pool
            ])  # (40, 384)

            # ── Selection ─────────────────────────────────────────────────
            final_ids, final_embs = [], []

            if use_mmr:
                final_ids, final_embs = mmr_rerank(
                    cand_embs_np, raw_pool, user_profile,
                    lambda_val=mmr_lambda, k=10,
                )
                final_embs = [
                    e if isinstance(e, np.ndarray) else np.array(e)
                    for e in final_embs
                ]
            else:
                # ── Canonical state vector ────────────────────────────────
                # Fields initialized to match env.reset() fresh-session
                # defaults: session_length=0, time_since_last=0, genre_diversity=0
                state_obj                    = UserState(user_id=uid)
                state_obj.rating_count       = len(user_hist)
                state_obj.avg_rating         = float(user_data["rating"].mean())
                state_obj.session_length     = 0
                state_obj.time_since_last    = 0.0
                state_obj.genre_diversity    = 0.0
                state_obj.recent_history_ids = user_hist[-5:]

                state_vec    = state_to_vector(state_obj, env)
                state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
                cand_tensor  = torch.FloatTensor(cand_embs_np).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    action_indices, _ = agent.choose_actions(
                        state_tensor,
                        cand_tensor,
                        deterministic=True,     # stable greedy eval — no sampling variance
                    )
                indices = action_indices[0].cpu().numpy()

                for idx in indices:
                    if idx < len(raw_pool):
                        final_ids.append(raw_pool[idx])
                        final_embs.append(cand_embs_np[idx])

            if not final_embs:
                continue

            slate_matrix = np.array(final_embs)   # (K, 384)
            positives    = user_to_positives.get(uid, set())

            rel  = float(np.mean(cosine_similarity(slate_matrix, user_profile)))
            div  = calculate_ild(slate_matrix)
            hit  = 1.0 if any(mid in positives for mid in final_ids) else 0.0
            ndcg = calculate_ndcg(final_ids, positives, k=10)

            total_rel.append(rel)
            total_div.append(div)
            total_hit10.append(hit)
            total_ndcg.append(ndcg)
            unique_items.update(final_ids)

        if not total_rel:
            return {
                "Model": name, "Relevance": 0.0, "ILD": 0.0,
                "Hit@10": 0.0, "NDCG@10": 0.0,
                "Coverage (%)": 0.0, "Unique Items": 0,
            }

        return {
            "Model"        : name,
            "Relevance"    : round(float(np.mean(total_rel)),   4),
            "ILD"          : round(float(np.mean(total_div)),   4),
            "Hit@10"       : round(float(np.mean(total_hit10)), 4),
            "NDCG@10"      : round(float(np.mean(total_ndcg)),  4),
            "Coverage (%)" : round(len(unique_items) / catalog_size * 100.0, 4),
            "Unique Items" : len(unique_items),
        }
    # ══════════════════════════════════════════════════════════════════════

    for name, path in PATHS.items():
        if not os.path.exists(path):
            print(f"  ⚠️  Skipping {name}  (not found: {path})")
            continue

        agent = SlateGenerator(
            STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
        ).to(DEVICE)
        agent.load_state_dict(
            torch.load(path, map_location=DEVICE, weights_only=True)  # PyTorch 2.6 compatible
        )
        agent.eval()
        results.append(eval_condition(name, agent=agent))

        if name == "BC Baseline":
            for lam in [0.3, 0.5, 0.7]:
                results.append(eval_condition(
                    f"MMR (λ={lam:.1f})",
                    use_mmr=True, mmr_lambda=lam,
                ))

    df = pd.DataFrame(results)[[
        "Model", "Hit@10", "NDCG@10", "ILD",
        "Coverage (%)", "Unique Items", "Relevance",
    ]]

    print("\n" + "=" * 70)
    print("FINAL RESULTS TABLE — MovieLens-25M")
    print("=" * 70)
    print(df.to_string(index=False, float_format="%.4f"))
    print("=" * 70)

    os.makedirs("submission_package", exist_ok=True)
    out_path = "submission_package/final_comprehensive_metrics_25m.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    run_eval()

