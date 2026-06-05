#!/usr/bin/env python3
# src/evaluation/significance_tests.py
# McNemar's paired significance tests — ML-1M and ML-25M

import os
import sys
import warnings
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.stats import chi2, binomtest
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore", category=DeprecationWarning)

sys.path.append(os.getcwd())

from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
from src.environments.slate_env import SlateRecSimEnvironment
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.environments.slate_env_ml1m import UserState as UserStateML1M
from src.environments.slate_env import UserState as UserState25M
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations as get_prec_ml1m,
    get_discovery_recommendations as get_disc_ml1m,
    _load_sbert_model_and_embeddings as load_sbert_ml1m,
)
from src.utils.candidate_generators import (
    get_precision_recommendations as get_prec_25m,
    get_discovery_recommendations as get_disc_25m,
    _load_sbert_model_and_embeddings as load_sbert_25m,
)

# --- CONFIG ---
SEED           = 42
EMBEDDING_DIM  = 384
NUM_CANDIDATES = 40
SLATE_SIZE     = 10
STATE_SIZE     = 389
HIDDEN_DIM     = 256
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# --- MODEL PATHS ---
# ML-1M: all confirmed correct from final_comprehensive_eval_ml1m.py
MODELS_ML1M = {
    "BC Baseline"    : "artifacts/models_act2/bc_baseline_agent_ml1m.pth",
    "Kronos (λ=0.25)": "artifacts/models_act3_kronos_ml1m_lambda025/generator_kronos_episode_4000.pth",
    "Kronos (λ=0.5)" : "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_15000.pth",
    "Pure AIRL (λ=0)": "artifacts/models_ablation_lambda0_ml1m/generator_kronos_episode_5000.pth",
    "Naive RL"       : "artifacts/models_naive_shaping_ml1m/generator_naive_shaping_episode_20000.pth",
}

MODELS_25M = {
    "BC Baseline"  : "artifacts/models_act2/bc_baseline_agent_25m.pth",
    "Kronos (Ours)": "artifacts/models_act3_kronos/generator_kronos_episode_12000.pth",
    "Naive RL"     : "artifacts/models_naive_shaping/generator_naive_shaping_episode_10000.pth",
}




DPP_BEST_THETA_ML1M  = 0.5
DPP_BEST_THETA_25M   = 2.0
MMR_BEST_LAMBDA_ML1M = 0.3
MMR_BEST_LAMBDA_25M  = 0.3


# --- MCNEMAR'S TEST ---
def mcnemar_test(hits_a: np.ndarray, hits_b: np.ndarray):
    """
    Standard McNemar's test for paired binary outcomes.
    b = A correct, B wrong (A wins)
    c = A wrong, B correct (B wins)
    chi-square for b+c >= 25, exact binomial otherwise.
    """
    assert len(hits_a) == len(hits_b)
    b = int(np.sum((hits_a == 1) & (hits_b == 0)))
    c = int(np.sum((hits_a == 0) & (hits_b == 1)))
    n = b + c

    if n == 0:
        return 0.0, 1.0, b, c

    if n >= 25:
        # Standard McNemar chi-square (1 df)
        stat = (b - c) ** 2 / (b + c)
        p    = 1.0 - chi2.cdf(stat, df=1)
    else:
        # Exact binomial (two-sided)
        stat = float(b - c)
        p    = binomtest(b, n, 0.5, alternative='two-sided').pvalue

    return stat, p, b, c


def format_p(p: float) -> str:
    if p < 0.001: return "p<0.001 ***"
    if p < 0.01:  return f"p={p:.3f} **"
    if p < 0.05:  return f"p={p:.3f} *"
    return        f"p={p:.3f} n.s."


# --- CANDIDATE POOL ---
def build_candidate_pool(uid, env, sbert_map, get_prec, get_disc):
    zero_vec  = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
    user_hist = user_data["movieId"].tolist()
    if not user_hist:
        return None, None, None, None

    hist_embs = [sbert_map[m].numpy() for m in user_hist if m in sbert_map]
    if not hist_embs:
        return None, None, None, None

    user_profile = np.mean(hist_embs, axis=0).reshape(1, -1)

    bpr_all     = get_prec(uid, n=120) or []
    sbert_cands = get_disc(user_hist[-5:], n=20) or []

    seen, raw_pool = set(), []
    for mid in bpr_all[:20] + sbert_cands + bpr_all[20:]:
        if mid not in seen:
            seen.add(mid)
            raw_pool.append(mid)
        if len(raw_pool) == NUM_CANDIDATES:
            break
    while len(raw_pool) < NUM_CANDIDATES and raw_pool:
        raw_pool.append(raw_pool[0])
    if not raw_pool:
        return None, None, None, None

    cand_embs = np.array([
        sbert_map[mid].numpy() if mid in sbert_map else zero_vec
        for mid in raw_pool
    ])
    return user_hist, user_profile, raw_pool, cand_embs


# --- AGENT INFERENCE ---
def agent_hits(agent, test_users, env, sbert_map,
               get_prec, get_disc, user_to_positives,
               use_ml1m_state, desc=""):
    hits = []
    for uid in tqdm(test_users, desc=f"  {desc}", leave=False):
        user_hist, user_profile, raw_pool, cand_embs = build_candidate_pool(
            uid, env, sbert_map, get_prec, get_disc)
        if raw_pool is None:
            hits.append(0)
            continue

        user_data = env.train_df[env.train_df["userId"] == uid]

        if use_ml1m_state:
            so = UserStateML1M(user_id=uid)
        else:
            so = UserState25M(user_id=uid)

        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        sv = state_to_vector(so, env)
        st = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)
        ct = torch.FloatTensor(cand_embs).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices, _ = agent.choose_actions(st, ct, deterministic=True)
        indices   = action_indices[0].cpu().numpy()
        final_ids = [raw_pool[i] for i in indices if i < len(raw_pool)]

        positives = user_to_positives.get(uid, set())
        hits.append(1 if any(m in positives for m in final_ids) else 0)

    return np.array(hits)


# --- DPP INFERENCE ---
def dpp_sample(cand_embs, rel_scores, theta=1.0, k=10):
    n      = len(cand_embs)
    normed = cand_embs / (np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-9)
    sim    = normed @ normed.T
    r      = np.clip(rel_scores.flatten(), 1e-9, 1.0)
    q      = r ** theta
    L      = np.outer(q, q) * sim
    np.fill_diagonal(L, q ** 2 + 1e-9)

    selected, remaining = [], list(range(n))
    for _ in range(min(k, n)):
        if not remaining:
            break
        if not selected:
            scores = np.array([L[i, i] for i in remaining])
        else:
            S        = np.array(selected)
            L_SS     = L[np.ix_(S, S)]
            try:    L_SS_inv = np.linalg.inv(L_SS)
            except: L_SS_inv = np.linalg.pinv(L_SS)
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


def dpp_hits(theta, test_users, env, sbert_map,
             get_prec, get_disc, user_to_positives, desc=""):
    hits = []
    for uid in tqdm(test_users, desc=f"  {desc}", leave=False):
        _, user_profile, raw_pool, cand_embs = build_candidate_pool(
            uid, env, sbert_map, get_prec, get_disc)
        if raw_pool is None:
            hits.append(0)
            continue
        rel_scores = cosine_similarity(cand_embs, user_profile).flatten()
        indices    = dpp_sample(cand_embs, rel_scores, theta=theta, k=SLATE_SIZE)
        final_ids  = [raw_pool[i] for i in indices]
        positives  = user_to_positives.get(uid, set())
        hits.append(1 if any(m in positives for m in final_ids) else 0)
    return np.array(hits)


# --- MMR INFERENCE ---
def mmr_rerank(cand_embs, cand_ids, user_profile, lam=0.5, k=10):
    selected  = []
    sims_user = cosine_similarity(cand_embs, user_profile).flatten()
    for _ in range(min(k, len(cand_ids))):
        best_score, best_idx = -float("inf"), -1
        for i in range(len(cand_ids)):
            if i in selected:
                continue
            rel = sims_user[i]
            div = (0.0 if not selected else
                   float(np.max(cosine_similarity(
                       cand_embs[i].reshape(1, -1), cand_embs[selected]))))
            score = lam * rel - (1.0 - lam) * div
            if score > best_score:
                best_score, best_idx = score, i
        if best_idx != -1:
            selected.append(best_idx)
    return [cand_ids[i] for i in selected]


def mmr_hits(lam, test_users, env, sbert_map,
             get_prec, get_disc, user_to_positives, desc=""):
    hits = []
    for uid in tqdm(test_users, desc=f"  {desc}", leave=False):
        _, user_profile, raw_pool, cand_embs = build_candidate_pool(
            uid, env, sbert_map, get_prec, get_disc)
        if raw_pool is None:
            hits.append(0)
            continue
        final_ids = mmr_rerank(cand_embs, raw_pool, user_profile,
                               lam=lam, k=SLATE_SIZE)
        positives = user_to_positives.get(uid, set())
        hits.append(1 if any(m in positives for m in final_ids) else 0)
    return np.array(hits)


# --- LOAD AGENT ---
def load_agent(path):
    agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM,
                           NUM_CANDIDATES).to(DEVICE)
    agent.load_state_dict(
        torch.load(path, map_location=DEVICE, weights_only=True))
    agent.eval()
    return agent


# --- RUN SIGNIFICANCE FOR ONE DATASET ---
def run_significance(dataset_label, env, sbert_map, get_prec, get_disc,
                     model_paths, dpp_theta, mmr_lam,
                     use_ml1m_state, out_csv):

    rng = np.random.default_rng(seed=SEED)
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

    print(f"\nCollecting per-user hit vectors — {dataset_label}...")
    hit_vectors = {}

    for name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"  ⚠️  SKIPPING {name} — NOT FOUND: {path}")
            continue
        print(f"  Inferring: {name}")
        agent = load_agent(path)
        hit_vectors[name] = agent_hits(
            agent, test_users, env, sbert_map,
            get_prec, get_disc, user_to_positives,
            use_ml1m_state, desc=name)

    print(f"  Inferring: DPP (θ={dpp_theta})")
    hit_vectors[f"DPP (θ={dpp_theta})"] = dpp_hits(
        dpp_theta, test_users, env, sbert_map,
        get_prec, get_disc, user_to_positives,
        desc=f"DPP θ={dpp_theta}")

    print(f"  Inferring: MMR (λ={mmr_lam})")
    hit_vectors[f"MMR (λ={mmr_lam})"] = mmr_hits(
        mmr_lam, test_users, env, sbert_map,
        get_prec, get_disc, user_to_positives,
        desc=f"MMR λ={mmr_lam}")

    # Sanity check — must match your locked CSVs exactly
    print(f"\n  Sanity check Hit@10 (must match final_comprehensive_metrics CSVs):")
    for name, hv in hit_vectors.items():
        print(f"    {name:<30}: {np.mean(hv):.4f}")

    kronos_key = "Kronos (λ=0.25)" if use_ml1m_state else "Kronos (Ours)"
    dpp_key    = f"DPP (θ={dpp_theta})"
    mmr_key    = f"MMR (λ={mmr_lam})"

    comparisons = []

    def add(name_a, name_b):
        if name_a not in hit_vectors or name_b not in hit_vectors:
            print(f"  ⚠️  Skipping comparison {name_a} vs {name_b} — one or both missing")
            return
        stat, p, b, c = mcnemar_test(hit_vectors[name_a], hit_vectors[name_b])
        comparisons.append({
            "Dataset"  : dataset_label,
            "Model A"  : name_a,
            "Model B"  : name_b,
            "A wins"   : b,
            "B wins"   : c,
            "χ²/stat"  : round(stat, 4),
            "p-value"  : round(p, 4),
            "Result"   : format_p(p),
        })

    add(kronos_key,    "BC Baseline")
    add(kronos_key,    dpp_key)
    add(kronos_key,    mmr_key)
    add(kronos_key,    "Naive RL")
    add(kronos_key,    "Pure AIRL (λ=0)")
    add("BC Baseline", dpp_key)
    add("BC Baseline", mmr_key)
    add("Naive RL",    "BC Baseline")
    add("Naive RL",    dpp_key)

    if not comparisons:
        print("  ⚠️  No comparisons produced — check model paths.")
        return hit_vectors, pd.DataFrame()

    df = pd.DataFrame(comparisons)

    print(f"\n{'='*70}")
    print(f"McNemar SIGNIFICANCE TABLE — {dataset_label}")
    print(f"{'='*70}")
    print(df[["Model A", "Model B", "A wins", "B wins",
              "p-value", "Result"]].to_string(index=False))
    print(f"{'='*70}")

    os.makedirs("submission_package", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}")

    return hit_vectors, df


# --- MAIN ---
if __name__ == "__main__":

    # Verify 25M paths before spending any compute
    print("Verifying model paths...")
    all_ok = True
    for name, path in {**MODELS_ML1M, **MODELS_25M}.items():
        exists = os.path.exists(path)
        status = "✅" if exists else "❌ MISSING"
        print(f"  {status}  {name}: {path}")
        if not exists:
            all_ok = False

    if not all_ok:
        print("\n⛔  Fix missing paths in MODELS_25M before running.")
        print("    Run: ls artifacts/models_act3_kronos/")
        print("         ls artifacts/models_naive_shaping/")
        sys.exit(1)

    print("\nAll paths verified ✅  Starting inference...\n")

    # ── ML-1M ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("DATASET: MovieLens-1M")
    print("=" * 70)
    env_1m = SlateRecSimEnvironmentML1M()
    _, sbert_1m, _, _ = load_sbert_ml1m()

    hv_1m, sig_1m = run_significance(
        dataset_label  = "MovieLens-1M",
        env            = env_1m,
        sbert_map      = sbert_1m,
        get_prec       = get_prec_ml1m,
        get_disc       = get_disc_ml1m,
        model_paths    = MODELS_ML1M,
        dpp_theta      = DPP_BEST_THETA_ML1M,
        mmr_lam        = MMR_BEST_LAMBDA_ML1M,
        use_ml1m_state = True,
        out_csv        = "submission_package/significance_tests_ml1m.csv",
    )

    # ── ML-25M ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("DATASET: MovieLens-25M")
    print("=" * 70)
    env_25m = SlateRecSimEnvironment()
    _, sbert_25m, _, _ = load_sbert_25m()

    hv_25m, sig_25m = run_significance(
        dataset_label  = "MovieLens-25M",
        env            = env_25m,
        sbert_map      = sbert_25m,
        get_prec       = get_prec_25m,
        get_disc       = get_disc_25m,
        model_paths    = MODELS_25M,
        dpp_theta      = DPP_BEST_THETA_25M,
        mmr_lam        = MMR_BEST_LAMBDA_25M,
        use_ml1m_state = False,
        out_csv        = "submission_package/significance_tests_25m.csv",
    )

    print("\n✅ All significance tests complete.")
