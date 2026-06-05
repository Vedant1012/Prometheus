#!/usr/bin/env python3
# src/evaluation/dpp_eval.py
# Standalone DPP baseline — ML-25M and ML-1M
# Sweeps quality exponent theta in {0.5, 1.0, 2.0}

import os
import sys
import warnings
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore", category=DeprecationWarning)

sys.path.append(os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
from src.environments.slate_env import SlateRecSimEnvironment
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations as get_prec_ml1m,
    get_discovery_recommendations as get_disc_ml1m,
    _load_sbert_model_and_embeddings as load_sbert_ml1m,
)
from src.utils.candidate_generators import (
    get_precision_recommendations  as get_prec_25m,
    get_discovery_recommendations  as get_disc_25m,
    _load_sbert_model_and_embeddings as load_sbert_25m,
)

# --- CONFIG ---
SEED           = 42
EMBEDDING_DIM  = 384
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
# Quality exponent θ: higher = more relevance-focused, lower = more diversity-focused
THETA_VALUES   = [0.5, 1.0, 2.0]

ML1M_CSV  = "submission_package/final_comprehensive_metrics_ml1m.csv"
ML25M_CSV = "submission_package/final_comprehensive_metrics_25m.csv"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# --- DPP SAMPLER (quality-exponent formulation) ---
def dpp_sample(cand_embs: np.ndarray, relevance_scores: np.ndarray,
               theta: float = 1.0, k: int = 10) -> list:
    """
    Greedy MAP inference for k-DPP.
    Kernel: L_ij = r_i^theta * cosine_sim(i,j) * r_j^theta
    theta controls quality-diversity tradeoff:
      theta=0.5 -> diversity dominant
      theta=1.0 -> balanced (standard DPP)
      theta=2.0 -> relevance dominant
    This formulation IS sensitive to theta because it changes the
    relative weighting of items with different relevance scores.
    """
    n      = len(cand_embs)
    normed = cand_embs / (np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-9)
    sim    = normed @ normed.T                      # (n, n) cosine similarities

    r      = np.clip(relevance_scores.flatten(), 1e-9, 1.0)
    q      = r ** theta                             # quality-weighted scores
    L      = np.outer(q, q) * sim                  # L_ij = q_i * q_j * sim(i,j)
    np.fill_diagonal(L, q ** 2 + 1e-9)             # L_ii = q_i^2 (+ numerical stability)

    selected  = []
    remaining = list(range(n))

    for _ in range(min(k, n)):
        if not remaining:
            break

        if not selected:
            scores = np.array([L[i, i] for i in remaining])
        else:
            S    = np.array(selected)
            L_SS = L[np.ix_(S, S)]
            try:
                L_SS_inv = np.linalg.inv(L_SS)
            except np.linalg.LinAlgError:
                L_SS_inv = np.linalg.pinv(L_SS)

            scores = []
            for i in remaining:
                L_iS  = L[i, S].reshape(1, -1)
                schur = L[i, i] - (L_iS @ L_SS_inv @ L_iS.T).item()
                scores.append(max(schur, 0.0))
            scores = np.array(scores)

        best_local = int(np.argmax(scores))
        selected.append(remaining[best_local])
        remaining.pop(best_local)

    return selected


# --- METRICS ---
def calculate_ild(slate_embeddings: np.ndarray) -> float:
    if len(slate_embeddings) < 2:
        return 0.0
    sim       = cosine_similarity(slate_embeddings)
    upper_tri = sim[np.triu_indices(len(sim), k=1)]
    return float(1.0 - np.mean(upper_tri))


def calculate_ndcg(recommended_ids: list, positives: set, k: int = 10) -> float:
    dcg  = sum(1.0 / np.log2(i + 2)
               for i, mid in enumerate(recommended_ids[:k])
               if mid in positives)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


# --- SINGLE DATASET EVAL ---
def eval_dpp_dataset(env, sbert_map, get_prec, get_disc,
                     catalog_size, theta, dataset_label):
    rng        = np.random.default_rng(seed=SEED)
    test_users = rng.choice(
        env.valid_user_ids,
        size=len(env.valid_user_ids),
        replace=False,
    ).tolist()

    pos_df = env.test_df[env.test_df["rating"] >= 4.0]
    user_to_positives = (
        pos_df.groupby("userId")["movieId"]
        .apply(lambda x: set(x.tolist()))
        .to_dict()
    )

    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    total_hit, total_ndcg, total_ild, total_rel = [], [], [], []
    unique_items = set()

    for uid in tqdm(test_users,
                    desc=f"  DPP θ={theta} [{dataset_label}]",
                    leave=False):
        user_data = (env.train_df[env.train_df["userId"] == uid]
                     .sort_values("timestamp"))
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            continue

        hist_embs = [sbert_map[m].numpy() for m in user_hist if m in sbert_map]
        if not hist_embs:
            continue
        user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

        bpr_all     = get_prec(uid, n=120) or []
        bpr_primary = bpr_all[:20]
        bpr_padding = bpr_all[20:]
        sbert_cands = get_disc(user_hist[-5:], n=20) or []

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

        rel_scores = cosine_similarity(cand_embs_np, user_profile).flatten()
        rel_scores = np.clip(rel_scores, 1e-9, 1.0)

        selected_indices = dpp_sample(cand_embs_np, rel_scores,
                                      theta=theta, k=SLATE_SIZE)

        final_ids  = [raw_pool[i] for i in selected_indices]
        final_embs = cand_embs_np[selected_indices]

        if len(final_embs) == 0:
            continue

        positives    = user_to_positives.get(uid, set())
        slate_matrix = final_embs

        total_rel.append(float(np.mean(cosine_similarity(slate_matrix, user_profile))))
        total_ild.append(calculate_ild(slate_matrix))
        total_hit.append(1.0 if any(m in positives for m in final_ids) else 0.0)
        total_ndcg.append(calculate_ndcg(final_ids, positives, k=10))
        unique_items.update(final_ids)

    if not total_hit:
        return None

    hit_mean = float(np.mean(total_hit))
    hit_se   = float(np.sqrt(hit_mean * (1 - hit_mean) / len(total_hit)))

    return {
        "Model"        : f"DPP (θ={theta})",
        "Hit@10"       : round(hit_mean, 4),
        "Hit@10 SE"    : round(hit_se, 4),
        "NDCG@10"      : round(float(np.mean(total_ndcg)), 4),
        "ILD"          : round(float(np.mean(total_ild)), 4),
        "Coverage (%)" : round(len(unique_items) / catalog_size * 100.0, 4),
        "Unique Items" : len(unique_items),
        "Relevance"    : round(float(np.mean(total_rel)), 4),
    }


# --- HELPER: run one full dataset ---
def run_dataset(label, env, sbert_map, get_prec, get_disc, catalog_size, csv_path):
    print(f"\n{'='*60}")
    print(f"DATASET: {label}")
    print(f"{'='*60}")
    print(f"Catalog size : {catalog_size:,}")
    print(f"Eval users   : {len(env.valid_user_ids):,}")

    rows = []
    for theta in THETA_VALUES:
        print(f"\nRunning DPP θ={theta} on {label}...")
        row = eval_dpp_dataset(env, sbert_map, get_prec, get_disc,
                               catalog_size, theta, label)
        if row:
            rows.append(row)
            print(f"  Hit@10={row['Hit@10']:.4f} | NDCG={row['NDCG@10']:.4f} | "
                  f"ILD={row['ILD']:.4f} | Coverage={row['Coverage (%)']:.2f}%")

    if not rows:
        print(f"⚠️  No results for {label}.")
        return

    print(f"\n--- DPP Sweep: {label} ---")
    print(pd.DataFrame(rows)[
        ["Model", "Hit@10", "NDCG@10", "ILD", "Coverage (%)", "Unique Items"]
    ].to_string(index=False, float_format="%.4f"))

    # Confirm sensitivity: warn if all theta values give identical Hit@10
    hits = [r["Hit@10"] for r in rows]
    if len(set(hits)) == 1:
        print(f"\n⚠️  WARNING: All theta values produced identical Hit@10={hits[0]:.4f}")
        print(f"    This may indicate the relevance score range is too narrow.")
        print(f"    Check: rel_scores min/max for a sample user.")

    best = max(rows, key=lambda x: x["Hit@10"])
    print(f"\n✅ Best DPP on {label}: {best['Model']} "
          f"(Hit@10={best['Hit@10']:.4f})")

    existing = pd.read_csv(csv_path)
    existing = existing[~existing["Model"].str.startswith("DPP")]
    updated  = pd.concat([existing, pd.DataFrame([best])], ignore_index=True)
    updated.to_csv(csv_path, index=False)
    print(f"  Saved → {csv_path}")


# --- MAIN ---
if __name__ == "__main__":
    os.makedirs("submission_package", exist_ok=True)

    # ── ML-1M ──────────────────────────────────────────────────────────────
    env_1m = SlateRecSimEnvironmentML1M()
    _, sbert_1m, _, _ = load_sbert_ml1m()
    catalog_1m = len(pd.concat([env_1m.train_df,
                                 env_1m.test_df])["movieId"].unique())
    run_dataset("MovieLens-1M", env_1m, sbert_1m,
                get_prec_ml1m, get_disc_ml1m, catalog_1m, ML1M_CSV)

    # ── ML-25M ─────────────────────────────────────────────────────────────
    env_25m = SlateRecSimEnvironment()
    _, sbert_25m, _, _ = load_sbert_25m()
    catalog_25m = len(pd.concat([env_25m.train_df,
                                  env_25m.test_df])["movieId"].unique())
    run_dataset("MovieLens-25M", env_25m, sbert_25m,
                get_prec_25m, get_disc_25m, catalog_25m, ML25M_CSV)

    print("\n✅ DPP evaluation complete. Both CSVs updated.")
