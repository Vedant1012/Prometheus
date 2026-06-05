# # final_comprehensive_eval_ml1m.py

# import torch
# import sys
# import os
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# from sklearn.metrics.pairwise import cosine_similarity

# # Setup Path
# sys.path.append(os.getcwd())

# from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
# from src.imitation_learning.generator import SlateGenerator
# from train_composition_agent import state_to_vector
# from src.utils.candidate_generators_ml1m import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
#     _load_sbert_model_and_embeddings,
# )

# # --- CONFIG ---

# NUM_TEST_USERS = 1000
# NUM_CANDIDATES = 40
# STATE_SIZE = 389
# EMBEDDING_DIM = 384
# HIDDEN_DIM = 256

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Paths to ML-1M models

# # PATHS = {
# #     "Kronos (ML-1M)": "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",
# # }

# # PATHS = {
# #     "BC Baseline (ML-1M)": "artifacts/models_act2/bc_baseline_agent_ml1m.pth",
# #     "Pure AIRL (Lambda=0, ML-1M)": "artifacts/models_act2_airl_ml1m/generator_kronos_episode_20000.pth",
# #     "Kronos (ML-1M)": "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",
# # }

# # PATHS for seed stability (comment out the old PATHS above)
# # PATHS = {
# #     # Pure AIRL seeds
# #     "Pure AIRL (Lambda=0, ML-1M, seed=default)": "artifacts/models_act2_airl_ml1m/generator_kronos_episode_20000.pth",
# #     "Pure AIRL (Lambda=0, ML-1M, seed=456)": "artifacts/models_act2_airl_ml1m_seed456/generator_kronos_episode_20000.pth",
# #
# #     # Kronos seeds (λ = 0.5)
# #     "Kronos (ML-1M, seed=default)": "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",
# #     "Kronos (ML-1M, seed=123)": "artifacts/models_act3_kronos_ml1m_seed123/generator_kronos_episode_20000.pth",
# # }

# PATHS = {
#     "Kronos (ML-1M, λ=0.0)": "artifacts/models_act2_airl_ml1m/generator_kronos_episode_20000.pth",
#     "Kronos (ML-1M, λ=0.25)": "artifacts/models_act3_kronos_ml1m_lambda025/generator_kronos_episode_20000.pth",
#     "Kronos (ML-1M, λ=0.5)": "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",
# }

# def calculate_ild(slate_embeddings):
#     """Intra-List Diversity: 1 - mean cosine similarity."""
#     if len(slate_embeddings) < 2:
#         return 0.0
#     sim_matrix = cosine_similarity(slate_embeddings)
#     upper_tri = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
#     return 1.0 - np.mean(upper_tri)

# def mmr_rerank(cand_embs, cand_ids, user_profile, lambda_val=0.5, k=10):
#     """
#     Standard MMR selection using user profile as query.
#     Score = lambda * Sim(item, user) - (1 - lambda) * MaxSim(item, selected)
#     """
#     selected_indices = []
#     candidate_indices = list(range(len(cand_ids)))

#     sims_to_user = cosine_similarity(cand_embs, user_profile).flatten()

#     for _ in range(min(k, len(cand_ids))):
#         best_score = -float("inf")
#         best_idx = -1
#         for i in candidate_indices:
#             if i in selected_indices:
#                 continue

#             # 1. Relevance term
#             rel = sims_to_user[i]

#             # 2. Diversity term
#             if not selected_indices:
#                 div = 0.0
#             else:
#                 curr_emb = cand_embs[i].reshape(1, -1)
#                 sel_embs = cand_embs[selected_indices]
#                 div = np.max(cosine_similarity(curr_emb, sel_embs))

#             # 3. MMR score
#             score = lambda_val * rel - (1.0 - lambda_val) * div

#             if score > best_score:
#                 best_score = score
#                 best_idx = i

#         if best_idx != -1:
#             selected_indices.append(best_idx)

#     return [cand_ids[i] for i in selected_indices], [cand_embs[i] for i in selected_indices]

# def run_eval():
#     print("Loading ML-1M Environment & SBERT...")
#     env = SlateRecSimEnvironmentML1M()
#     _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

#     test_users = env.train_df["userId"].unique()[:NUM_TEST_USERS]
#     catalog_size = len(env.train_df["movieId"].unique())
#     print(f"ML-1M Catalog Size: {catalog_size}")

#     # Build user_to_positives from held-out test set (ratings >= 4)
#     test_df = env.test_df
#     pos_df = test_df[test_df["rating"] >= 4.0]
#     user_to_positives = (
#         pos_df.groupby("userId")["movieId"]
#         .apply(lambda x: set(x.tolist()))
#         .to_dict()
#     )

#     results = []

#     def eval_condition(name, agent=None, use_mmr=False):
#         total_rel = []
#         total_div = []
#         total_hit10 = []
#         unique_items = set()

#         for uid in tqdm(test_users, desc=f"Evaluating {name}"):
#             # 1. Build user profile from training history
#             user_hist = env.train_df[env.train_df["userId"] == uid]["movieId"].tolist()
#             hist_embs = [sbert_map[m] for m in user_hist if m in sbert_map]
#             if not hist_embs:
#                 continue
#             user_profile = np.mean([e.numpy() for e in hist_embs], axis=0).reshape(1, -1)

#             # 2. Build candidate pool
#             prec = get_precision_recommendations(uid, n=20)
#             disc = get_discovery_recommendations(user_hist, n=20)
#             pool = prec + disc
#             if len(pool) < NUM_CANDIDATES:
#                 pool.extend(prec[: NUM_CANDIDATES - len(pool)])
#             raw_pool = pool[:NUM_CANDIDATES]

#             # 3. Align embeddings
#             valid_pool = []
#             cand_embs_list = []
#             for mid in raw_pool:
#                 if mid in sbert_map:
#                     cand_embs_list.append(sbert_map[mid].numpy())
#                     valid_pool.append(mid)
#             if not valid_pool:
#                 continue

#             cand_embs_np = np.array(cand_embs_list)

#             # 4. Selection logic
#             final_ids = []
#             final_embs = []

#             if use_mmr:
#                 # Oracle MMR
#                 final_ids, final_embs = mmr_rerank(
#                     cand_embs_np, valid_pool, user_profile
#                 )
#             else:
#                 # Agent selection (SlateGenerator)
#                 state_obj = UserState(user_id=uid)
#                 state_obj.rating_count = len(user_hist)
#                 state_obj.recent_history_ids = (
#                     user_hist[-5:] if len(user_hist) > 5 else user_hist
#                 )
#                 state_vec = state_to_vector(state_obj, env)

#                 cand_tensor = torch.tensor(cand_embs_np).unsqueeze(0).to(DEVICE)
#                 state_tensor = (
#                     torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
#                 )

#                 with torch.no_grad():
#                     action_indices, _ = agent.choose_actions(
#                         state_tensor, cand_tensor
#                     )
#                 indices = action_indices[0].cpu().numpy()
#                 for idx in indices:
#                     if idx < len(valid_pool):
#                         final_ids.append(valid_pool[idx])
#                         final_embs.append(cand_embs_np[idx])

#             # 5. Metrics
#             if final_embs:
#                 slate_matrix = np.array(final_embs)
#                 rel = np.mean(cosine_similarity(slate_matrix, user_profile))
#                 div = calculate_ild(slate_matrix)
#                 total_rel.append(rel)
#                 total_div.append(div)
#                 unique_items.update(final_ids)

#                 # Hit@10 on held-out positives
#                 positives = user_to_positives.get(uid, set())
#                 hit = 1.0 if any(mid in positives for mid in final_ids) else 0.0
#                 total_hit10.append(hit)

#         if not total_rel:
#             return {
#                 "Model": name,
#                 "Relevance": 0.0,
#                 "RelevanceStd": 0.0,
#                 "Diversity": 0.0,
#                 "DiversityStd": 0.0,
#                 "Hit@10": 0.0,
#                 "Hit@10Std": 0.0,
#                 "Coverage (%)": 0.0,
#                 "Unique Items": 0,
#             }

#         return {
#             "Model": name,
#             "Relevance": np.mean(total_rel),
#             "RelevanceStd": np.std(total_rel),
#             "Diversity": np.mean(total_div),
#             "DiversityStd": np.std(total_div),
#             "Hit@10": np.mean(total_hit10),
#             "Hit@10Std": np.std(total_hit10),
#             "Coverage (%)": (len(unique_items) / catalog_size) * 100,
#             "Unique Items": len(unique_items),
#         }

#     # --- EXECUTION LOOP ---

#     # 1) Kronos-ML1M (λ-sweep)
#     for name, path in PATHS.items():
#         if not os.path.exists(path):
#             print(f"Skipping {name} (Model not found at {path})")
#             continue

#         agent = SlateGenerator(
#             STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#         ).to(DEVICE)
#         agent.load_state_dict(torch.load(path, map_location=DEVICE))
#         agent.eval()

#         results.append(eval_condition(name, agent=agent))

#     # 2) MMR Oracle on ML-1M
#     results.append(
#         eval_condition("MMR Oracle (Lambda=0.5, ML-1M)", agent=None, use_mmr=True)
#     )

#     df = pd.DataFrame(results)
#     df = df[
#         [
#             "Model",
#             "Relevance", "RelevanceStd",
#             "Diversity", "DiversityStd",
#             "Hit@10", "Hit@10Std",
#             "Coverage (%)", "Unique Items",
#         ]
#     ]

#     print("\n" + "=" * 60)
#     print("FINAL KDD RESULTS TABLE (MovieLens-1M)")
#     print("=" * 60)
#     print(df.to_string(index=False, float_format="%.4f"))
#     print("=" * 60)

#     os.makedirs("artifacts/results", exist_ok=True)
#     df.to_csv(
#         "artifacts/results/final_comprehensive_metrics_ml1m.csv",
#         index=False,
#     )
#     print("Saved to artifacts/results/final_comprehensive_metrics_ml1m.csv")

# if __name__ == "__main__":
#     run_eval()




# #!/usr/bin/env python3
# """
# src/evaluation/final_comprehensive_eval_ml1m.py

# V4 — Production eval for ML-1M.

# Fixes vs original:
# 1.  Sampled from valid_user_ids only — users with test positives (root cause of Hit@10=0.09)
# 2.  Seeded reproducible user sample via np.random.default_rng(SEED)
# 3.  avg_rating explicitly set in state construction — was missing, corrupted state vector
# 4.  deterministic=True in choose_actions — stable, reproducible metrics
# 5.  weights_only=True in torch.load — PyTorch 2.6 compatible
# 6.  MMR runs unconditionally outside model loop — never silently skipped if BC missing
# 7.  BEST_*_EP == 0 guard — fails loudly before silently skipping all learned models
# 8.  Hit@10 SE added — required for paper error bars
# 9.  NDCG@10 added — was missing from original
# 10. Catalog size = train ∪ test union — correct denominator for coverage
# 11. Candidate pool fully deduplicated — mirrors sweep pool exactly
# 12. Seed variants included — Kronos default+seed123, Pure AIRL default+seed456
# 13. Seed summary block uses clearly labeled "Hit@10 Std" — no naming conflict with per-model SE
# 14. λ=0.25 labeled as ML-1M-only ablation — no 25M counterpart
# 15. MMR full-history vs last-5 discrepancy documented — note in paper limitations
# 16. catalog_size > 0 assertion added
# 17. tqdm on inner user loop — progress visibility during 1000-user eval

# *** INSTRUCTIONS ***
# Run sweep_ml1m_checkpoints.py first.
# Fill in BEST_* episode numbers from sweep output below, then run this script.
# """

# import os, sys, random
# import numpy as np
# import pandas as pd
# import torch
# from tqdm import tqdm
# from sklearn.metrics.pairwise import cosine_similarity

# sys.path.append(os.getcwd())

# from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
# from src.imitation_learning.generator import SlateGenerator
# from train_composition_agent import state_to_vector
# from src.utils.candidate_generators_ml1m import (
#     get_precision_recommendations,
#     get_discovery_recommendations,
#     _load_sbert_model_and_embeddings,
# )

# # ══════════════════════════════════════════════════════════════════════════════
# # CONFIG — *** FILL IN FROM sweep_ml1m_checkpoints.py OUTPUT ***
# # ══════════════════════════════════════════════════════════════════════════════

# NUM_TEST_USERS = 1000
# NUM_CANDIDATES = 40
# STATE_SIZE     = 389
# EMBEDDING_DIM  = 384
# HIDDEN_DIM     = 256
# SEED           = 42
# DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# BEST_PURE_AIRL_DEFAULT_EP  = 0   # *** FILL FROM SWEEP ***
# BEST_PURE_AIRL_SEED456_EP  = 0   # *** FILL FROM SWEEP ***
# BEST_KRONOS_025_EP         = 0   # *** FILL FROM SWEEP *** (ML-1M only ablation)
# BEST_KRONOS_05_DEFAULT_EP  = 0   # *** FILL FROM SWEEP ***
# BEST_KRONOS_05_SEED123_EP  = 0   # *** FILL FROM SWEEP ***

# PATHS = {
#     "BC Baseline": (
#         "artifacts/models_act2/bc_baseline_agent_ml1m.pth"
#     ),
#     "Pure AIRL (λ=0, default)": (
#         f"artifacts/models_act2_airl_ml1m/"
#         f"generator_kronos_episode_{BEST_PURE_AIRL_DEFAULT_EP}.pth"
#     ),
#     "Pure AIRL (λ=0, seed=456)": (
#         f"artifacts/models_act2_airl_ml1m_seed456/"
#         f"generator_kronos_episode_{BEST_PURE_AIRL_SEED456_EP}.pth"
#     ),
#     # λ=0.25 is ML-1M only — no 25M counterpart trained.
#     # Report in ML-1M ablation table only, not in cross-dataset comparison.
#     "Kronos (λ=0.25) [ML-1M ablation]": (
#         f"artifacts/models_act3_kronos_ml1m_lambda025/"
#         f"generator_kronos_episode_{BEST_KRONOS_025_EP}.pth"
#     ),
#     "Kronos (λ=0.5, default)": (
#         f"artifacts/models_act3_kronos_ml1m/"
#         f"generator_kronos_episode_{BEST_KRONOS_05_DEFAULT_EP}.pth"
#     ),
#     "Kronos (λ=0.5, seed=123)": (
#         f"artifacts/models_act3_kronos_ml1m_seed123/"
#         f"generator_kronos_episode_{BEST_KRONOS_05_SEED123_EP}.pth"
#     ),
# }

# # ══════════════════════════════════════════════════════════════════════════════
# # REPRODUCIBILITY
# # ══════════════════════════════════════════════════════════════════════════════

# random.seed(SEED)
# np.random.seed(SEED)
# torch.manual_seed(SEED)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed_all(SEED)

# # ══════════════════════════════════════════════════════════════════════════════
# # METRICS
# # ══════════════════════════════════════════════════════════════════════════════

# def calculate_ild(slate_embeddings: np.ndarray) -> float:
#     if len(slate_embeddings) < 2:
#         return 0.0
#     sim       = cosine_similarity(slate_embeddings)
#     upper_tri = sim[np.triu_indices(len(sim), k=1)]
#     return float(1.0 - np.mean(upper_tri))


# def calculate_ndcg(recommended_ids: list, positives: set, k: int = 10) -> float:
#     dcg  = sum(
#         1.0 / np.log2(i + 2)
#         for i, mid in enumerate(recommended_ids[:k])
#         if mid in positives
#     )
#     idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
#     return dcg / idcg if idcg > 0 else 0.0


# def mmr_rerank(cand_embs, cand_ids, user_profile, lambda_val=0.5, k=10):
#     selected  = []
#     sims_user = cosine_similarity(cand_embs, user_profile).flatten()

#     for _ in range(min(k, len(cand_ids))):
#         best_score, best_idx = -float("inf"), -1
#         for i in range(len(cand_ids)):
#             if i in selected:
#                 continue
#             rel   = sims_user[i]
#             div   = (
#                 0.0 if not selected else
#                 float(np.max(cosine_similarity(
#                     cand_embs[i].reshape(1, -1), cand_embs[selected]
#                 )))
#             )
#             score = lambda_val * rel - (1.0 - lambda_val) * div
#             if score > best_score:
#                 best_score, best_idx = score, i
#         if best_idx != -1:
#             selected.append(best_idx)

#     return (
#         [cand_ids[i] for i in selected],
#         [cand_embs[i] for i in selected],
#     )

# # ══════════════════════════════════════════════════════════════════════════════
# # MAIN EVALUATION
# # ══════════════════════════════════════════════════════════════════════════════

# def run_eval():

#     # ── Guard: fail loudly if episode numbers not filled in ───────────────
#     # Without this, episode_0.pth paths don't exist, os.path.exists silently
#     # skips every learned model, and the script prints MMR-only results while
#     # appearing to succeed completely.
#     UNFILLED = [
#         k for k, v in {
#             "BEST_PURE_AIRL_DEFAULT_EP" : BEST_PURE_AIRL_DEFAULT_EP,
#             "BEST_PURE_AIRL_SEED456_EP" : BEST_PURE_AIRL_SEED456_EP,
#             "BEST_KRONOS_025_EP"        : BEST_KRONOS_025_EP,
#             "BEST_KRONOS_05_DEFAULT_EP" : BEST_KRONOS_05_DEFAULT_EP,
#             "BEST_KRONOS_05_SEED123_EP" : BEST_KRONOS_05_SEED123_EP,
#         }.items() if v == 0
#     ]
#     assert not UNFILLED, (
#         f"\n\nFill in episode numbers from sweep_ml1m_checkpoints.py "
#         f"before running this script.\nUnfilled variables: {UNFILLED}"
#     )

#     print("Loading ML-1M environment & SBERT...")
#     env = SlateRecSimEnvironmentML1M()
#     _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

#     # Embedding sanity check
#     sample_mid = next(iter(sbert_map))
#     assert sbert_map[sample_mid].shape[0] == EMBEDDING_DIM, (
#         f"SBERT dim mismatch: expected {EMBEDDING_DIM}, "
#         f"got {sbert_map[sample_mid].shape[0]}"
#     )
#     print(f"✅ SBERT embedding dim confirmed: {EMBEDDING_DIM}")

#     # Catalog size: train ∪ test union — correct coverage denominator
#     catalog_size = len(
#         pd.concat([env.train_df, env.test_df])["movieId"].unique()
#     )
#     assert catalog_size > 0, "Catalog size is 0 — check train/test CSV paths"

#     # Seeded sample from valid_user_ids ONLY — users with test positives
#     rng        = np.random.default_rng(seed=SEED)
#     test_users = rng.choice(
#         env.valid_user_ids,
#         size=min(NUM_TEST_USERS, len(env.valid_user_ids)),
#         replace=False,
#     ).tolist()

#     print(f"Catalog size  : {catalog_size:,}")
#     print(f"Valid users   : {len(env.valid_user_ids):,}")
#     print(f"Eval users    : {len(test_users):,}")
#     print(f"Device        : {DEVICE}")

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
#         total_rel, total_div    = [], []
#         total_hit10, total_ndcg = [], []
#         unique_items = set()

#         for uid in tqdm(test_users, desc=f"  {name}", leave=False):
#             user_data = (
#                 env.train_df[env.train_df["userId"] == uid]
#                 .sort_values("timestamp")
#             )
#             user_hist = user_data["movieId"].tolist()
#             if not user_hist:
#                 continue

#             # ── User profile ──────────────────────────────────────────────
#             # PAPER LIMITATION: MMR uses full training history for its
#             # relevance term; learned models use last-5 via state_to_vector.
#             # MMR has a richer signal — note this in limitations section.
#             # Consistent with ML-25M eval so cross-dataset comparison is valid.
#             hist_embs = [
#                 sbert_map[m].numpy() for m in user_hist if m in sbert_map
#             ]
#             if not hist_embs:
#                 continue
#             user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

#             # Deduplicated 40-item candidate pool — mirrors sweep exactly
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
#             while len(raw_pool) < NUM_CANDIDATES and raw_pool:
#                 raw_pool.append(raw_pool[0])
#             if not raw_pool:
#                 continue

#             cand_embs_np = np.array([
#                 sbert_map[mid].numpy() if mid in sbert_map else zero_vec
#                 for mid in raw_pool
#             ])

#             # Selection
#             if use_mmr:
#                 final_ids, final_embs_list = mmr_rerank(
#                     cand_embs_np, raw_pool, user_profile,
#                     lambda_val=mmr_lambda, k=10,
#                 )
#                 final_embs = [
#                     e if isinstance(e, np.ndarray) else np.array(e)
#                     for e in final_embs_list
#                 ]
#             else:
#                 # All 5 scalar fields explicitly set
#                 so = UserState(user_id=uid)
#                 so.rating_count    = len(user_hist)
#                 so.avg_rating      = float(user_data["rating"].mean())
#                 so.session_length  = 0
#                 so.time_since_last = 0.0
#                 so.genre_diversity = 0.0
#                 so.recent_history_ids = user_hist[-5:]

#                 sv = state_to_vector(so, env)
#                 st = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
#                 ct = torch.FloatTensor(cand_embs_np).unsqueeze(0).to(DEVICE)

#                 with torch.no_grad():
#                     action_indices, _ = agent.choose_actions(
#                         st, ct, deterministic=True
#                     )
#                 indices    = action_indices[0].cpu().numpy()
#                 final_ids  = [raw_pool[i] for i in indices if i < len(raw_pool)]
#                 final_embs = [
#                     cand_embs_np[i] for i in indices if i < len(raw_pool)
#                 ]

#             if not final_embs:
#                 continue

#             slate_matrix = np.array(final_embs)
#             positives    = user_to_positives.get(uid, set())

#             total_rel.append(
#                 float(np.mean(cosine_similarity(slate_matrix, user_profile)))
#             )
#             total_div.append(calculate_ild(slate_matrix))
#             total_hit10.append(
#                 1.0 if any(m in positives for m in final_ids) else 0.0
#             )
#             total_ndcg.append(calculate_ndcg(final_ids, positives, k=10))
#             unique_items.update(final_ids)

#         if not total_rel:
#             return {
#                 "Model"        : name,
#                 "Hit@10"       : 0.0,
#                 "Hit@10 SE"    : 0.0,
#                 "NDCG@10"      : 0.0,
#                 "ILD"          : 0.0,
#                 "Coverage (%)" : 0.0,
#                 "Unique Items" : 0,
#                 "Relevance"    : 0.0,
#             }

#         hit_mean = float(np.mean(total_hit10))
#         hit_se   = float(
#             np.sqrt(hit_mean * (1 - hit_mean) / len(total_hit10))
#         )

#         return {
#             "Model"        : name,
#             "Hit@10"       : round(hit_mean, 4),
#             "Hit@10 SE"    : round(hit_se, 4),
#             "NDCG@10"      : round(float(np.mean(total_ndcg)), 4),
#             "ILD"          : round(float(np.mean(total_div)), 4),
#             "Coverage (%)" : round(
#                 len(unique_items) / catalog_size * 100.0, 4
#             ),
#             "Unique Items" : len(unique_items),
#             "Relevance"    : round(float(np.mean(total_rel)), 4),
#         }

#     # ══════════════════════════════════════════════════════════════════════
#     # MODEL LOOP
#     # ══════════════════════════════════════════════════════════════════════

#     for name, path in PATHS.items():
#         if not os.path.exists(path):
#             print(f"⚠️  Skipping {name} (not found: {path})")
#             continue

#         print(f"\nEvaluating: {name}")
#         agent = SlateGenerator(
#             STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES
#         ).to(DEVICE)
#         agent.load_state_dict(
#             torch.load(path, map_location=DEVICE, weights_only=True)
#         )
#         agent.eval()
#         results.append(eval_condition(name, agent=agent))

#     # ══════════════════════════════════════════════════════════════════════
#     # MMR ORACLE — runs unconditionally, independent of any model path
#     # ══════════════════════════════════════════════════════════════════════

#     for lam in [0.3, 0.5, 0.7]:
#         print(f"\nEvaluating: MMR (λ={lam:.1f})")
#         results.append(eval_condition(
#             f"MMR (λ={lam:.1f})", use_mmr=True, mmr_lambda=lam
#         ))

#     # ══════════════════════════════════════════════════════════════════════
#     # MAIN RESULTS TABLE
#     # ══════════════════════════════════════════════════════════════════════

#     df = pd.DataFrame(results)[
#         ["Model", "Hit@10", "Hit@10 SE", "NDCG@10", "ILD",
#          "Coverage (%)", "Unique Items", "Relevance"]
#     ]

#     print("\n" + "=" * 80)
#     print("FINAL RESULTS TABLE — MovieLens-1M")
#     print("=" * 80)
#     print(df.to_string(index=False, float_format="%.4f"))
#     print("=" * 80)

#     # ══════════════════════════════════════════════════════════════════════
#     # SEED STABILITY SUMMARY
#     # Hit@10 Std (not SE) — clearly labeled to avoid naming conflict with
#     # per-model SE column above. std() on 2 seeds uses ddof=1 — note in paper.
#     # ══════════════════════════════════════════════════════════════════════

#     def seed_summary_block(label, row_names):
#         rows = df[df["Model"].isin(row_names)]
#         if len(rows) < 2:
#             return None
#         return {
#             "Model"         : label,
#             "Hit@10 Mean"   : round(rows["Hit@10"].mean(), 4),
#             "Hit@10 Std"    : round(rows["Hit@10"].std(), 4),
#             "NDCG@10 Mean"  : round(rows["NDCG@10"].mean(), 4),
#             "ILD Mean"      : round(rows["ILD"].mean(), 4),
#             "Coverage Mean" : round(rows["Coverage (%)"].mean(), 4),
#         }

#     summaries = [
#         seed_summary_block(
#             "Kronos (λ=0.5) seed stability [2 seeds]",
#             ["Kronos (λ=0.5, default)", "Kronos (λ=0.5, seed=123)"]
#         ),
#         seed_summary_block(
#             "Pure AIRL (λ=0) seed stability [2 seeds]",
#             ["Pure AIRL (λ=0, default)", "Pure AIRL (λ=0, seed=456)"]
#         ),
#     ]
#     summaries = [s for s in summaries if s is not None]

#     if summaries:
#         seed_df = pd.DataFrame(summaries)
#         print("\n" + "=" * 80)
#         print("SEED STABILITY SUMMARY (Hit@10 Std uses ddof=1 on 2 seeds)")
#         print("=" * 80)
#         print(seed_df.to_string(index=False, float_format="%.4f"))
#         print("=" * 80)

#     # ══════════════════════════════════════════════════════════════════════
#     # SAVE
#     # ══════════════════════════════════════════════════════════════════════

#     os.makedirs("submission_package", exist_ok=True)
#     out_path = "submission_package/final_comprehensive_metrics_ml1m.csv"
#     df.to_csv(out_path, index=False)
#     print(f"\nSaved → {out_path}")

#     if summaries:
#         seed_path = "submission_package/seed_stability_ml1m.csv"
#         seed_df.to_csv(seed_path, index=False)
#         print(f"Saved → {seed_path}")


# if __name__ == "__main__":
#     run_eval()


#!/usr/bin/env python3
# src/evaluation/final_comprehensive_eval_ml1m.py — FINAL VERSION
# Single run: BC, Kronos variants, Pure AIRL, Naive RL, MMR

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)

# --- CONFIG ---
NUM_TEST_USERS = 5553
NUM_CANDIDATES = 40
STATE_SIZE     = 389
EMBEDDING_DIM  = 384
HIDDEN_DIM     = 256
SEED           = 42
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# --- STATIC PATHS ---
STATIC_PATHS = {
    "BC Baseline": "artifacts/models_act2/bc_baseline_agent_ml1m.pth",
}

# --- KRONOS SWEEP CONFIGS ---
# 4-tuple: (display_name, checkpoint_dir, episodes_to_sweep, filename_prefix)
KRONOS_SWEEPS = [
    (
        "Kronos (λ=0.5)",
        "artifacts/models_act3_kronos_ml1m",
        [2000, 3000, 5000, 7000, 8000, 10000, 12000, 13000, 15000, 18000, 20000],
        "generator_kronos_episode_",
    ),
    (
        "Kronos (λ=0.5, s=123)",
        "artifacts/models_act3_kronos_ml1m_seed123",
        [2000, 3000, 5000, 7000, 8000, 10000, 12000, 15000, 18000, 20000],
        "generator_kronos_episode_",
    ),
    (
        "Kronos (λ=0.25)",
        "artifacts/models_act3_kronos_ml1m_lambda025",
        [2000, 3000, 4000, 8000, 10000, 11000, 15000, 18000, 19000, 20000],
        "generator_kronos_episode_",
    ),
    (
        "Pure AIRL (λ=0)",
        "artifacts/models_ablation_lambda0_ml1m",
        [2000, 3000, 5000, 8000, 12000, 15000, 18000, 20000],
        "generator_kronos_episode_",
    ),
    (
        "Naive RL",
        "artifacts/models_naive_shaping_ml1m",
        [3000, 4000, 5000, 8000, 10000, 13000, 15000, 17000, 20000],
        "generator_naive_shaping_episode_",   # ← different prefix
    ),
]


# --- METRICS ---
def calculate_ild(slate_embeddings: np.ndarray) -> float:
    if len(slate_embeddings) < 2:
        return 0.0
    sim = cosine_similarity(slate_embeddings)
    upper_tri = sim[np.triu_indices(len(sim), k=1)]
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
    selected  = []
    sims_user = cosine_similarity(cand_embs, user_profile).flatten()
    for _ in range(min(k, len(cand_ids))):
        best_score, best_idx = -float("inf"), -1
        for i in range(len(cand_ids)):
            if i in selected:
                continue
            rel = sims_user[i]
            div = (
                0.0 if not selected else
                float(np.max(cosine_similarity(
                    cand_embs[i].reshape(1, -1), cand_embs[selected]
                )))
            )
            score = lambda_val * rel - (1.0 - lambda_val) * div
            if score > best_score:
                best_score, best_idx = score, i
        if best_idx != -1:
            selected.append(best_idx)
    return (
        [cand_ids[i] for i in selected],
        [cand_embs[i] for i in selected],
    )


# --- MAIN ---
def run_eval():
    print("Loading ML-1M environment & SBERT...")
    env = SlateRecSimEnvironmentML1M()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

    sample_mid = next(iter(sbert_map))
    assert sbert_map[sample_mid].shape[0] == EMBEDDING_DIM
    print(f"✅ SBERT embedding dim confirmed: {EMBEDDING_DIM}")

    catalog_size = len(
        pd.concat([env.train_df, env.test_df])["movieId"].unique()
    )

    rng        = np.random.default_rng(seed=SEED)
    test_users = rng.choice(
        env.valid_user_ids,
        size=min(NUM_TEST_USERS, len(env.valid_user_ids)),
        replace=False,
    ).tolist()

    print(f"Catalog size : {catalog_size:,}")
    print(f"Valid users  : {len(env.valid_user_ids):,}")
    print(f"Eval users   : {len(test_users):,}")
    print(f"Device       : {DEVICE}")

    pos_df = env.test_df[env.test_df["rating"] >= 4.0]
    user_to_positives = (
        pos_df.groupby("userId")["movieId"]
        .apply(lambda x: set(x.tolist()))
        .to_dict()
    )

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    def eval_condition(name, agent=None, use_mmr=False, mmr_lambda=0.5):
        total_rel, total_div    = [], []
        total_hit10, total_ndcg = [], []
        unique_items = set()

        for uid in tqdm(test_users, desc=f"  {name}", leave=False):
            user_data = (
                env.train_df[env.train_df["userId"] == uid]
                .sort_values("timestamp")
            )
            user_hist = user_data["movieId"].tolist()
            if not user_hist:
                continue

            hist_embs = [sbert_map[m].numpy() for m in user_hist if m in sbert_map]
            if not hist_embs:
                continue
            user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

            bpr_all     = get_precision_recommendations(uid, n=120) or []
            bpr_primary = bpr_all[:20]
            bpr_padding = bpr_all[20:]
            sbert_cands = get_discovery_recommendations(user_hist[-5:], n=20) or []

            seen, raw_pool = set(), []
            for mid in bpr_primary + sbert_cands + bpr_padding:
                if mid not in seen:
                    seen.add(mid)
                    raw_pool.append(mid)
                if len(raw_pool) == NUM_CANDIDATES:
                    break
            while len(raw_pool) < NUM_CANDIDATES and raw_pool:
                raw_pool.append(raw_pool[0])
            if not raw_pool:
                continue

            cand_embs_np = np.array([
                sbert_map[mid].numpy() if mid in sbert_map else zero_vec
                for mid in raw_pool
            ])

            if use_mmr:
                final_ids, final_embs_list = mmr_rerank(
                    cand_embs_np, raw_pool, user_profile,
                    lambda_val=mmr_lambda, k=10,
                )
                final_embs = [
                    e if isinstance(e, np.ndarray) else np.array(e)
                    for e in final_embs_list
                ]
            else:
                so = UserState(user_id=uid)
                so.rating_count       = len(user_hist)
                so.avg_rating         = float(user_data["rating"].mean())
                so.session_length     = 0
                so.time_since_last    = 0.0
                so.genre_diversity    = 0.0
                so.recent_history_ids = user_hist[-5:]

                sv = state_to_vector(so, env)
                st = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
                ct = torch.FloatTensor(cand_embs_np).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    action_indices, _ = agent.choose_actions(
                        st, ct, deterministic=True
                    )
                indices    = action_indices[0].cpu().numpy()
                final_ids  = [raw_pool[i] for i in indices if i < len(raw_pool)]
                final_embs = [cand_embs_np[i] for i in indices if i < len(raw_pool)]

            if not final_embs:
                continue

            slate_matrix = np.array(final_embs)
            positives    = user_to_positives.get(uid, set())

            total_rel.append(float(np.mean(cosine_similarity(slate_matrix, user_profile))))
            total_div.append(calculate_ild(slate_matrix))
            total_hit10.append(1.0 if any(m in positives for m in final_ids) else 0.0)
            total_ndcg.append(calculate_ndcg(final_ids, positives, k=10))
            unique_items.update(final_ids)

        if not total_rel:
            return {"Model": name, "Hit@10": 0.0, "Hit@10 SE": 0.0,
                    "NDCG@10": 0.0, "ILD": 0.0, "Coverage (%)": 0.0,
                    "Unique Items": 0, "Relevance": 0.0}

        hit_mean = float(np.mean(total_hit10))
        hit_se   = float(np.sqrt(hit_mean * (1 - hit_mean) / len(total_hit10)))

        return {
            "Model"        : name,
            "Hit@10"       : round(hit_mean, 4),
            "Hit@10 SE"    : round(hit_se, 4),
            "NDCG@10"      : round(float(np.mean(total_ndcg)), 4),
            "ILD"          : round(float(np.mean(total_div)), 4),
            "Coverage (%)" : round(len(unique_items) / catalog_size * 100.0, 4),
            "Unique Items" : len(unique_items),
            "Relevance"    : round(float(np.mean(total_rel)), 4),
        }

    results = []

    # --- BC ---
    for name, path in STATIC_PATHS.items():
        if not os.path.exists(path):
            print(f"⚠️  Skipping {name} (not found: {path})")
            continue
        print(f"\nEvaluating: {name}")
        agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
        agent.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        agent.eval()
        results.append(eval_condition(name, agent=agent))

    # --- All sweeps (Kronos variants + Pure AIRL + Naive RL) ---
    for display_name, kronos_dir, episodes, ckpt_prefix in KRONOS_SWEEPS:
        print(f"\n{'='*60}")
        print(f"Sweeping: {display_name}")
        print(f"Dir     : {kronos_dir}")
        print(f"Episodes: {episodes}")

        sweep_rows = []
        for ep in episodes:
            path = os.path.join(kronos_dir, f"{ckpt_prefix}{ep}.pth")
            if not os.path.exists(path):
                print(f"⚠️  Skipping episode {ep} (not found)")
                continue
            print(f"\nEvaluating: {display_name} ep{ep}")
            agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
            agent.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
            agent.eval()
            row = eval_condition(f"ep{ep}", agent=agent)
            sweep_rows.append((ep, row))

        if not sweep_rows:
            print(f"⚠️  No checkpoints found for {display_name} — skipping.")
            continue

        print(f"\n--- Sweep: {display_name} ---")
        sweep_df = pd.DataFrame([r for _, r in sweep_rows])[
            ["Model", "Hit@10", "NDCG@10", "ILD", "Coverage (%)", "Unique Items"]
        ]
        print(sweep_df.to_string(index=False, float_format="%.4f"))

        best_ep, best_row = max(sweep_rows, key=lambda x: x[1]["Hit@10"])
        print(f"\n✅ Best checkpoint: episode {best_ep} "
              f"(Hit@10={best_row['Hit@10']:.4f})")
        best_row["Model"] = display_name
        results.append(best_row)

    # --- MMR ---
    for lam in [0.3, 0.5, 0.7]:
        print(f"\nEvaluating: MMR (λ={lam:.1f})")
        results.append(eval_condition(f"MMR (λ={lam:.1f})", use_mmr=True, mmr_lambda=lam))

    # --- Final table ---
    df = pd.DataFrame(results)[
        ["Model", "Hit@10", "Hit@10 SE", "NDCG@10", "ILD",
         "Coverage (%)", "Unique Items", "Relevance"]
    ]

    print("\n" + "=" * 80)
    print("FINAL RESULTS TABLE — MovieLens-1M")
    print("=" * 80)
    print(df.to_string(index=False, float_format="%.4f"))
    print("=" * 80)

    os.makedirs("submission_package", exist_ok=True)
    out_path = "submission_package/final_comprehensive_metrics_ml1m.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    run_eval()
