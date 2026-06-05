#!/usr/bin/env python3
"""
compute_sasrec_pvalue.py — Compute Kronos vs SASRec paired significance tests.

Strategy:
  1. Evaluate SASRec on the SAME 1000 users (seed=42 RNG, same as run_significance_tests.py)
  2. Load Kronos Full per-episode scores from existing artifacts/per_episode_scores.csv
  3. Run the SAME statistical tests as run_significance_tests.py:
       - Welch's t-test (two-sided) for NDCG@10, ILD, α-NDCG
       - McNemar's test for Hit Rate
  4. Report raw and Bonferroni-corrected p-values (n=120, matching paper §4.1)

Uses IDENTICAL candidate pool construction, metrics, and RNG as run_significance_tests.py.
"""

import os, sys, json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy import stats
import joblib

sys.path.insert(0, os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment
from src.baselines.sasrec import SASRec
from src.utils.candidate_generators import (
    _load_sbert_model_and_embeddings,
    get_precision_recommendations as bpr_25m,
    get_discovery_recommendations as sbert_25m,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 384
NUM_CANDIDATES = 40
SLATE_SIZE = 10
MAX_SEQ_LEN = 50
N_EPISODES = 1000
SEED = 42  # MUST match run_significance_tests.py line 187

# Bonferroni correction factor — matches paper §4.1 line 428-430:
# "Bonferroni correction (n = 120 comparisons: 10 models × 4 metrics × 3 datasets)"
N_BONF = 120


# ── Metrics (COPIED from run_significance_tests.py lines 85-139) ─────────────
def ndcg_at_k(slate_ids, positives, k=10):
    dcg, idcg = 0.0, 0.0
    for i, mid in enumerate(slate_ids[:k]):
        if mid in positives:
            dcg += 1.0 / np.log2(i + 2)
    for i in range(min(len(positives), k)):
        idcg += 1.0 / np.log2(i + 2)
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
    sim = embs @ embs.T
    n = len(embs)
    return float(1.0 - (sim.sum() - n) / (n * (n - 1)))


def alpha_ndcg_at_k(slate, positives, item_embeddings, alpha=0.5, k=10):
    positives = set(positives)
    if not positives:
        return 0.0
    slate = slate[:k]
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    def get_emb(mid):
        v = item_embeddings.get(mid, zero_vec)
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)

    dcg, seen_embs = 0.0, []
    for rank, item in enumerate(slate):
        if item in positives:
            item_emb = get_emb(item)
            item_norm = np.linalg.norm(item_emb) + 1e-9
            if not seen_embs:
                novelty = 1.0
            else:
                sims = [float(np.dot(item_emb, e) /
                       (item_norm * (np.linalg.norm(e) + 1e-9)))
                        for e in seen_embs]
                novelty = (1 - alpha) ** sum(s > 0.5 for s in sims)
            dcg += novelty / np.log2(rank + 2)
            seen_embs.append(item_emb)

    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg if idcg > 0 else 0.0


# ── Statistical tests (COPIED from run_significance_tests.py lines 244-260) ──
def welch_safe(a, b):
    """Two-tailed Welch's t-test — matches test used in run_significance_tests.py."""
    try:
        t, p = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
        return float(t), float(p)
    except Exception:
        return np.nan, np.nan


def mcnemar_safe(hits_a, hits_b):
    """McNemar's test for binary hit/miss — matches run_significance_tests.py."""
    n10 = int(np.sum((hits_a == 1) & (hits_b == 0)))
    n01 = int(np.sum((hits_a == 0) & (hits_b == 1)))
    b, c = n10, n01
    if (b + c) == 0:
        return np.nan, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(stat), float(stats.chi2.sf(stat, df=1))


# ── Candidate pool (COPIED from run_significance_tests.py lines 145-163) ─────
def build_pool(uid, user_hist, movie_embeddings):
    zero_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    bpr_all = bpr_25m(uid, n=120) or []
    sbert_c = sbert_25m(user_hist[-5:], n=20) or []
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
    return pool


def main():
    print("=" * 70)
    print("  KRONOS vs SASREC — PAIRED SIGNIFICANCE TESTS")
    print(f"  Episodes: {N_EPISODES} | Seed: {SEED} | Device: {DEVICE}")
    print(f"  Tests: Welch's t (NDCG, ILD, α-NDCG) + McNemar (Hit Rate)")
    print(f"  Bonferroni: n={N_BONF} (matches paper §4.1)")
    print("=" * 70)

    # ── Load environment ─────────────────────────────────────────────────
    print("\n[1/4] Loading ML-25M environment...")
    env = SlateRecSimEnvironment()
    _load_sbert_model_and_embeddings()
    movie_emb = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()
    }
    user_to_pos = (
        env.test_df[env.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # ── Load SASRec ──────────────────────────────────────────────────────
    print("[2/4] Loading SASRec model...")
    sasrec_map = joblib.load("artifacts/models_sasrec_ml25m/sasrec_ml25m_item_map.pkl")
    item_to_idx = sasrec_map["item_to_idx"]
    num_items = sasrec_map["num_items"]

    model = SASRec(
        num_items=num_items, max_seq_len=MAX_SEQ_LEN,
        hidden_dim=128, num_heads=2, num_blocks=2, dropout=0.0,
    ).to(DEVICE)
    model.load_state_dict(torch.load(
        "artifacts/models_sasrec_ml25m/sasrec_ml25m.pth",
        map_location=DEVICE, weights_only=False,
    ))
    model.eval()
    print(f"  SASRec loaded: {num_items:,} items")

    # ── Evaluate SASRec on SAME 1000 users ───────────────────────────────
    # Uses identical RNG as run_significance_tests.py line 187:
    #   rng = np.random.default_rng(seed=42)
    # Each model in that script gets its own rng starting from seed=42,
    # so every model evaluates on the SAME 1000 user sequence.
    print(f"\n[3/4] Evaluating SASRec on {N_EPISODES} users (seed={SEED})...")
    rng = np.random.default_rng(seed=SEED)

    sasrec_ndcgs, sasrec_hits, sasrec_ilds, sasrec_andcgs = [], [], [], []

    for _ in tqdm(range(N_EPISODES), desc="SASRec eval"):
        uid = int(rng.choice(env.valid_user_ids))
        # Match run_significance_tests.py lines 191-192:
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()

        if not user_hist:
            sasrec_ndcgs.append(0.0)
            sasrec_hits.append(0)
            sasrec_ilds.append(0.0)
            sasrec_andcgs.append(0.0)
            continue

        pool_ids = build_pool(uid, user_hist, movie_emb)

        # SASRec scoring over the SAME candidate pool
        seq = [item_to_idx.get(iid, 0) for iid in user_hist[-MAX_SEQ_LEN:]]
        padded = [0] * (MAX_SEQ_LEN - len(seq)) + seq
        input_tensor = torch.LongTensor([padded]).to(DEVICE)
        cand_indices = [item_to_idx.get(iid, 0) for iid in pool_ids]
        cand_tensor = torch.LongTensor([cand_indices]).to(DEVICE)

        with torch.no_grad():
            scores = model.predict(input_tensor, cand_tensor)
            top_indices = scores[0].argsort(descending=True)[:SLATE_SIZE].tolist()

        slate = [pool_ids[i] for i in top_indices]
        positives = user_to_pos.get(uid, set())

        sasrec_ndcgs.append(ndcg_at_k(slate, positives))
        sasrec_hits.append(1 if any(m in positives for m in slate) else 0)
        sasrec_ilds.append(ild_score(slate, movie_emb))
        sasrec_andcgs.append(alpha_ndcg_at_k(slate, positives, movie_emb))

    sasrec_ndcgs = np.array(sasrec_ndcgs, dtype=np.float64)
    sasrec_hits = np.array(sasrec_hits, dtype=np.int32)
    sasrec_ilds = np.array(sasrec_ilds, dtype=np.float64)
    sasrec_andcgs = np.array(sasrec_andcgs, dtype=np.float64)

    # ── Load Kronos Full scores from existing CSV ────────────────────────
    print("\n[4/4] Loading Kronos Full scores from per_episode_scores.csv...")
    df = pd.read_csv("artifacts/per_episode_scores.csv")
    kronos_25m = df[(df["dataset"] == "ML-25M") & (df["model"] == "Kronos Full")].reset_index(drop=True)

    kronos_ndcgs = kronos_25m["ndcg"].values.astype(np.float64)
    kronos_hits = kronos_25m["hit"].values.astype(np.int32)
    kronos_ilds = kronos_25m["ild"].values.astype(np.float64)
    kronos_andcgs = kronos_25m["alpha_ndcg"].values.astype(np.float64)

    assert len(kronos_ndcgs) == N_EPISODES, \
        f"Expected {N_EPISODES} Kronos episodes, got {len(kronos_ndcgs)}"

    # ── Paired Tests ─────────────────────────────────────────────────────
    def bonf(p):
        return min(p * N_BONF, 1.0) if not np.isnan(p) else np.nan

    def sig_label(pb):
        if np.isnan(pb): return "n/a"
        if pb < 0.001: return "***"
        if pb < 0.01: return "**"
        if pb < 0.05: return "*"
        return "n.s."

    print("\n" + "=" * 90)
    print("  KRONOS FULL vs SASREC — ML-25M (Paired, N=1,000)")
    print("  Tests: Welch's t (continuous) + McNemar (binary)")
    print(f"  Bonferroni correction: n={N_BONF}")
    print("=" * 90)

    results = {}

    # NDCG@10 — Welch's t
    t_stat, p_raw = welch_safe(kronos_ndcgs, sasrec_ndcgs)
    p_b = bonf(p_raw)
    results["NDCG@10"] = {
        "kronos_mean": float(np.mean(kronos_ndcgs)),
        "sasrec_mean": float(np.mean(sasrec_ndcgs)),
        "winner": "Kronos" if np.mean(kronos_ndcgs) > np.mean(sasrec_ndcgs) else "SASRec",
        "test": "Welch's t",
        "t_stat": float(t_stat),
        "p_raw": float(p_raw),
        "p_bonferroni": float(p_b),
        "significance": sig_label(p_b),
    }
    print(f"\n  NDCG@10 (Welch's t):")
    print(f"    Kronos Full:  {np.mean(kronos_ndcgs):.4f} ± {stats.sem(kronos_ndcgs):.4f}")
    print(f"    SASRec:       {np.mean(sasrec_ndcgs):.4f} ± {stats.sem(sasrec_ndcgs):.4f}")
    print(f"    Winner:       {results['NDCG@10']['winner']}")
    print(f"    t={t_stat:.4f}, p={p_raw:.6f} (raw) → {p_b:.6f} (Bonferroni) {sig_label(p_b)}")

    # ILD — Welch's t
    t_stat, p_raw = welch_safe(kronos_ilds, sasrec_ilds)
    p_b = bonf(p_raw)
    results["ILD"] = {
        "kronos_mean": float(np.mean(kronos_ilds)),
        "sasrec_mean": float(np.mean(sasrec_ilds)),
        "winner": "Kronos" if np.mean(kronos_ilds) > np.mean(sasrec_ilds) else "SASRec",
        "test": "Welch's t",
        "t_stat": float(t_stat),
        "p_raw": float(p_raw),
        "p_bonferroni": float(p_b),
        "significance": sig_label(p_b),
    }
    print(f"\n  ILD (Welch's t):")
    print(f"    Kronos Full:  {np.mean(kronos_ilds):.4f} ± {stats.sem(kronos_ilds):.4f}")
    print(f"    SASRec:       {np.mean(sasrec_ilds):.4f} ± {stats.sem(sasrec_ilds):.4f}")
    print(f"    Winner:       {results['ILD']['winner']}")
    print(f"    t={t_stat:.4f}, p={p_raw:.6f} (raw) → {p_b:.6f} (Bonferroni) {sig_label(p_b)}")

    # Hit Rate — McNemar's test (binary)
    mc_stat, p_raw = mcnemar_safe(kronos_hits, sasrec_hits)
    p_b = bonf(p_raw)
    results["Hit Rate"] = {
        "kronos_mean": float(np.mean(kronos_hits)),
        "sasrec_mean": float(np.mean(sasrec_hits)),
        "winner": "Kronos" if np.mean(kronos_hits) > np.mean(sasrec_hits) else "SASRec",
        "test": "McNemar",
        "chi2_stat": float(mc_stat) if not np.isnan(mc_stat) else None,
        "p_raw": float(p_raw),
        "p_bonferroni": float(p_b),
        "significance": sig_label(p_b),
    }
    print(f"\n  Hit Rate (McNemar):")
    print(f"    Kronos Full:  {np.mean(kronos_hits):.4f}")
    print(f"    SASRec:       {np.mean(sasrec_hits):.4f}")
    print(f"    Winner:       {results['Hit Rate']['winner']}")
    print(f"    χ²={mc_stat:.4f}, p={p_raw:.6f} (raw) → {p_b:.6f} (Bonferroni) {sig_label(p_b)}")

    # α-NDCG — Welch's t
    t_stat, p_raw = welch_safe(kronos_andcgs, sasrec_andcgs)
    p_b = bonf(p_raw)
    results["alpha_NDCG"] = {
        "kronos_mean": float(np.mean(kronos_andcgs)),
        "sasrec_mean": float(np.mean(sasrec_andcgs)),
        "winner": "Kronos" if np.mean(kronos_andcgs) > np.mean(sasrec_andcgs) else "SASRec",
        "test": "Welch's t",
        "t_stat": float(t_stat),
        "p_raw": float(p_raw),
        "p_bonferroni": float(p_b),
        "significance": sig_label(p_b),
    }
    print(f"\n  α-NDCG (Welch's t):")
    print(f"    Kronos Full:  {np.mean(kronos_andcgs):.4f} ± {stats.sem(kronos_andcgs):.4f}")
    print(f"    SASRec:       {np.mean(sasrec_andcgs):.4f} ± {stats.sem(sasrec_andcgs):.4f}")
    print(f"    Winner:       {results['alpha_NDCG']['winner']}")
    print(f"    t={t_stat:.4f}, p={p_raw:.6f} (raw) → {p_b:.6f} (Bonferroni) {sig_label(p_b)}")

    print("\n" + "=" * 90)

    # ── Save per-episode SASRec scores ───────────────────────────────────
    sasrec_rows = []
    for i in range(N_EPISODES):
        sasrec_rows.append({
            "dataset": "ML-25M",
            "model": "SASRec",
            "episode": i,
            "ndcg": float(sasrec_ndcgs[i]),
            "hit": int(sasrec_hits[i]),
            "ild": float(sasrec_ilds[i]),
            "alpha_ndcg": float(sasrec_andcgs[i]),
        })
    sasrec_df = pd.DataFrame(sasrec_rows)
    sasrec_df.to_csv("artifacts/per_episode_scores_sasrec_ml25m.csv", index=False)

    # Save results summary
    with open("artifacts/kronos_vs_sasrec_significance.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Per-episode SASRec scores → artifacts/per_episode_scores_sasrec_ml25m.csv")
    print(f"✅ Significance results    → artifacts/kronos_vs_sasrec_significance.json")


if __name__ == "__main__":
    main()
