#!/usr/bin/env python3
"""
run_significance_tests.py — Paired statistical tests for Kronos paper.
Metrics: NDCG@10 (Welch's t), Hit Rate (McNemar), ILD (Welch's t), α-NDCG (Welch's t)
Bonferroni: 6 pairs × 2 datasets × 4 metrics = 48 comparisons
Models: Kronos Full, Kronos No-Context, DQN, Pure AIRL
"""

import os, sys, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, joblib
from tqdm import tqdm
from scipy import stats
from itertools import combinations

sys.path.insert(0, os.getcwd())

from src.environments.slate_env       import SlateRecSimEnvironment,     UserState as UserState25M
from src.environments.slate_env_ml1m  import SlateRecSimEnvironmentML1M, UserState as UserState1M
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import (
    get_precision_recommendations    as bpr_25m,
    get_discovery_recommendations    as sbert_25m,
    _load_sbert_model_and_embeddings as load_sbert_25m,
)
from src.utils.candidate_generators_ml1m import (
    get_precision_recommendations    as bpr_1m,
    get_discovery_recommendations    as sbert_1m,
    _load_sbert_model_and_embeddings as load_sbert_1m,
)
from train_composition_agent import state_to_vector

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--device",   type=str, default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()
DEVICE = torch.device(args.device)

STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM = 389, 384, 256
NUM_CANDIDATES, SLATE_SIZE = 40, 10
INPUT_DIM = STATE_SIZE + EMBEDDING_DIM


# ── DQN ───────────────────────────────────────────────────────────────────────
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


# ── BC / PURE AIRL (LSTM) ─────────────────────────────────────────────────────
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
# SCORE COLLECTION
# ══════════════════════════════════════════════════════════════════════════════
def collect_scores(label, model_type, ckpt_path, env, movie_embeddings,
                   bpr_fn, sbert_fn, user_to_pos, UserStateCls, is_25m=False):
    print(f"  Collecting: {label}")

    if model_type == "kronos":
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    elif model_type == "bc":
        model = BCModel().to(DEVICE)
    else:
        model = SlateQNetwork().to(DEVICE)

    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    if model_type == "bc":
        sd = remap_lstm_keys(sd)
    model.load_state_dict(sd)
    model.eval()

    ndcgs, hits, ilds, alpha_ndcgs = [], [], [], []
    rng = np.random.default_rng(seed=42)

    for _ in tqdm(range(args.episodes), desc=f"    {label}", leave=False):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            ndcgs.append(0.0); hits.append(0); ilds.append(0.0); alpha_ndcgs.append(0.0)
            continue

        pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)
        cand_t = cand_embs.unsqueeze(0).to(DEVICE)

        so = UserStateCls(user_id=uid)
        so.rating_count       = len(user_hist)
        so.avg_rating         = float(user_data["rating"].mean())
        so.session_length     = 0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]

        # if is_25m:
        #     ts = pd.to_datetime(user_data["timestamp"], format="mixed").astype("int64").values / 1e9
        # else:
        #     ts = user_data["timestamp"].astype(float).values
        # so.time_since_last = (float(ts[-1] - ts[-2]) / (86400 * 30) if len(ts) >= 2 else 0.0)
        so.time_since_last = 0.0

        state_t = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            if model_type == "kronos":
                action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
                slate = [pool_ids[i] for i in action_indices[0].tolist()]
            elif model_type == "bc":
                scores  = model(state_t, cand_t)[0]
                top_idx = scores.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]
            else:
                q_vals  = model(state_t, cand_t)[0]
                top_idx = q_vals.topk(SLATE_SIZE).indices.cpu().tolist()
                slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]

        positives = user_to_pos.get(uid, set())
        ndcgs.append(ndcg_at_k(slate, positives))
        hits.append(1 if any(m in positives for m in slate) else 0)
        ilds.append(ild_score(slate, movie_embeddings))
        alpha_ndcgs.append(alpha_ndcg_at_k(slate, positives, movie_embeddings))

    return (np.array(ndcgs,       dtype=np.float64),
            np.array(hits,        dtype=np.int32),
            np.array(ilds,        dtype=np.float64),
            np.array(alpha_ndcgs, dtype=np.float64))


# ══════════════════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ══════════════════════════════════════════════════════════════════════════════
def welch_safe(a, b):
    """Two-tailed Welch's t-test — matches test used in paper."""
    try:
        t, p = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
        return float(t), float(p)
    except Exception:
        return np.nan, np.nan


def mcnemar_safe(hits_a, hits_b):
    n10 = int(np.sum((hits_a == 1) & (hits_b == 0)))
    n01 = int(np.sum((hits_a == 0) & (hits_b == 1)))
    b, c = n10, n01
    if (b + c) == 0:
        return np.nan, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(stat), float(stats.chi2.sf(stat, df=1))


def run_pairwise_tests(scores_dict, dataset_label, n_comp):
    rows = []
    def bonf(p): return min(p * n_comp, 1.0) if not np.isnan(p) else np.nan
    def sig(pb):  return "✅" if (not np.isnan(pb) and pb < 0.05) else "❌"

    for label_a, label_b in combinations(list(scores_dict.keys()), 2):
        ndcg_a, hits_a, ild_a, andcg_a = scores_dict[label_a]
        ndcg_b, hits_b, ild_b, andcg_b = scores_dict[label_b]

        w_stat,  w_p  = welch_safe(ndcg_a,  ndcg_b)
        mc_stat, mc_p = mcnemar_safe(hits_a, hits_b)
        wi_stat, wi_p = welch_safe(ild_a,   ild_b)
        wa_stat, wa_p = welch_safe(andcg_a, andcg_b)

        rows.append({
            "dataset":           dataset_label,
            "model_a":           label_a,
            "model_b":           label_b,
            "mean_ndcg_a":       float(np.mean(ndcg_a)),
            "mean_ndcg_b":       float(np.mean(ndcg_b)),
            "ndcg_winner":       label_a if np.mean(ndcg_a) > np.mean(ndcg_b) else label_b,
            "welch_ndcg_p":      w_p,
            "welch_ndcg_pb":     bonf(w_p),
            "ndcg_sig":          sig(bonf(w_p)),
            "mean_hit_a":        float(np.mean(hits_a)),
            "mean_hit_b":        float(np.mean(hits_b)),
            "hit_winner":        label_a if np.mean(hits_a) > np.mean(hits_b) else label_b,
            "mcnemar_p":         mc_p,
            "mcnemar_pb":        bonf(mc_p),
            "hit_sig":           sig(bonf(mc_p)),
            "mean_ild_a":        float(np.mean(ild_a)),
            "mean_ild_b":        float(np.mean(ild_b)),
            "ild_winner":        label_a if np.mean(ild_a) > np.mean(ild_b) else label_b,
            "welch_ild_p":       wi_p,
            "welch_ild_pb":      bonf(wi_p),
            "ild_sig":           sig(bonf(wi_p)),
            "mean_andcg_a":      float(np.mean(andcg_a)),
            "mean_andcg_b":      float(np.mean(andcg_b)),
            "andcg_winner":      label_a if np.mean(andcg_a) > np.mean(andcg_b) else label_b,
            "welch_andcg_p":     wa_p,
            "welch_andcg_pb":    bonf(wa_p),
            "andcg_sig":         sig(bonf(wa_p)),
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 70)
    print("  KRONOS — SIGNIFICANCE TESTS (NDCG + Hit + ILD + α-NDCG)")
    print(f"  Episodes : {args.episodes} | Device : {DEVICE} | Seed : 42")
    # print(f"  Bonferroni n=48 (6 pairs × 2 datasets × 4 metrics)")
    print(f"  Bonferroni n=80 (10 pairs × 2 datasets × 4 metrics)")
    print("=" * 70)

    os.makedirs("artifacts", exist_ok=True)

    print("\n[ML-1M] Loading...")
    env_1m = SlateRecSimEnvironmentML1M()
    load_sbert_1m()
    movie_emb_1m = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                    for k, v in joblib.load("artifacts/ml1m_movie_embeddings.pkl").items()}
    pos_1m = (env_1m.test_df[env_1m.test_df["rating"] >= 4.0]
              .groupby("userId")["movieId"].apply(set).to_dict())

    print("\n[ML-25M] Loading...")
    env_25m = SlateRecSimEnvironment()
    load_sbert_25m()
    movie_emb_25m = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                     for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}
    pos_25m = (env_25m.test_df[env_25m.test_df["rating"] >= 4.0]
               .groupby("userId")["movieId"].apply(set).to_dict())

    # ── MODEL REGISTRY — all ep 20,000 (no cherry-picking) ────────────────
    MODELS_1M = [
        ("Kronos Full",       "kronos", "artifacts/models_act3_kronos_ml1m/generator_kronos_episode_20000.pth",             env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, False),
        ("Kronos λ=0.25",    "kronos", "artifacts/models_act3_kronos_ml1m_lambda025/generator_kronos_episode_20000.pth", env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, False),
        ("Kronos No-Context", "kronos", "artifacts/models_act3_kronos_ml1m_no_context/generator_kronos_episode_20000.pth",   env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, False),
        ("DQN",               "dqn",    "artifacts/models_dqn_ml1m/dqn_episode20000.pth",                                   env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, False),
        ("Pure AIRL",         "bc",     "artifacts/models_act2_airl_ml1m/generator_kronos_episode_20000.pth",               env_1m, movie_emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, False),
    ]

    MODELS_25M = [
        ("Kronos Full",       "kronos", "artifacts/models_act3_kronos_ml25m_lambda050/generator_kronos_episode_20000.pth",               env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, True),
        ("Kronos λ=0.25",    "kronos", "artifacts/models_act3_kronos_lambda025/generator_kronos_lambda025_episode_20000.pth", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, True),
        ("Kronos No-Context", "kronos", "artifacts/models_act3_kronos_ml25m_no_context_v2/generator_kronos_episode_20000.pth", env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, True),
        ("DQN",               "dqn",    "artifacts/models_dqn_ml25m/dqn_episode20000.pth",                                 env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, True),
        ("Pure AIRL",         "bc",     "artifacts/models_act2_airl/generator_airl_episode_20000.pth",                      env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, True),
    ]

    N_COMP = 80  # C(5,2)=10 pairs × 2 datasets × 4 metrics



    scores_1m, scores_25m, per_ep_rows = {}, {}, []

    print("\n[ML-1M] Collecting scores...")
    for label, mtype, ckpt, env, emb, bpr_fn, sf, pos, USC, i25 in MODELS_1M:
        if not os.path.exists(ckpt):
            print(f"  ⚠️  Missing: {ckpt}"); continue
        n, h, il, an = collect_scores(label, mtype, ckpt, env, emb, bpr_fn, sf, pos, USC, i25)
        scores_1m[label] = (n, h, il, an)
        for i, (nv, hv, iv, av) in enumerate(zip(n, h, il, an)):
            per_ep_rows.append({"dataset": "ML-1M",  "model": label, "episode": i,
                                 "ndcg": nv, "hit": hv, "ild": iv, "alpha_ndcg": av})

    print("\n[ML-25M] Collecting scores...")
    for label, mtype, ckpt, env, emb, bpr_fn, sf, pos, USC, i25 in MODELS_25M:
        if not os.path.exists(ckpt):
            print(f"  ⚠️  Missing: {ckpt}"); continue
        n, h, il, an = collect_scores(label, mtype, ckpt, env, emb, bpr_fn, sf, pos, USC, i25)
        scores_25m[label] = (n, h, il, an)
        for i, (nv, hv, iv, av) in enumerate(zip(n, h, il, an)):
            per_ep_rows.append({"dataset": "ML-25M", "model": label, "episode": i,
                                 "ndcg": nv, "hit": hv, "ild": iv, "alpha_ndcg": av})

    pd.DataFrame(per_ep_rows).to_csv("artifacts/per_episode_scores.csv", index=False)
    print("\n✅ Per-episode scores saved.")

    # N_COMP = 48
    all_results  = run_pairwise_tests(scores_1m,  "ML-1M",  N_COMP)
    all_results += run_pairwise_tests(scores_25m, "ML-25M", N_COMP)

    print("\n" + "=" * 150)
    print("  SIGNIFICANCE RESULTS (Bonferroni n=80, α=0.05)")
    print("=" * 150)
    print(f"  {'Dataset':<8} {'Model A':<22} {'Model B':<22} "
          f"{'NDCG p(raw)':>12} {'Nsig':>5} "
          f"{'Hit p(raw)':>12} {'Hsig':>5} "
          f"{'ILD p(raw)':>12} {'Isig':>5} "
          f"{'αNDCG p(raw)':>13} {'Asig':>5}")
    print("-" * 150)
    for r in all_results:
        print(f"  {r['dataset']:<8} {r['model_a']:<22} {r['model_b']:<22} "
              f"{r['welch_ndcg_p']:>12.4f} {r['ndcg_sig']:>5} "
              f"{r['mcnemar_p']:>12.4f} {r['hit_sig']:>5} "
              f"{r['welch_ild_p']:>12.4f} {r['ild_sig']:>5} "
              f"{r['welch_andcg_p']:>13.4f} {r['andcg_sig']:>5}")
    print("=" * 150)

    print("\n── KEY COMPARISONS ──")
    key_pairs = {
        ("Kronos λ=0.25", "DQN"),            # main claim: ILD win, no NDCG sacrifice
        ("Kronos λ=0.25", "Pure AIRL"),       # ablation: diversity reg matters
        ("Kronos λ=0.25", "Kronos Full"),     # over-regularization finding
        ("Kronos λ=0.25", "Kronos No-Context"), # context ablation
    }

    for r in all_results:
        pair = (r["model_a"], r["model_b"])
        if pair in key_pairs or (pair[1], pair[0]) in key_pairs:
            print(
                f"\n  [{r['dataset']}] {r['model_a']} vs {r['model_b']}"
                f"\n    NDCG@10  : {r['mean_ndcg_a']:.4f} vs {r['mean_ndcg_b']:.4f} → {r['ndcg_winner']}  p={r['welch_ndcg_p']:.4f} (bonf={r['welch_ndcg_pb']:.4f}) {r['ndcg_sig']}"
                f"\n    Hit Rate : {r['mean_hit_a']:.4f} vs {r['mean_hit_b']:.4f} → {r['hit_winner']}  p={r['mcnemar_p']:.4f} (bonf={r['mcnemar_pb']:.4f}) {r['hit_sig']}"
                f"\n    ILD      : {r['mean_ild_a']:.4f} vs {r['mean_ild_b']:.4f} → {r['ild_winner']}  p={r['welch_ild_p']:.4f} (bonf={r['welch_ild_pb']:.4f}) {r['ild_sig']}"
                f"\n    α-NDCG   : {r['mean_andcg_a']:.4f} vs {r['mean_andcg_b']:.4f} → {r['andcg_winner']}  p={r['welch_andcg_p']:.4f} (bonf={r['welch_andcg_pb']:.4f}) {r['andcg_sig']}"
            )

    pd.DataFrame(all_results).to_csv("artifacts/significance_results.csv", index=False)
    print(f"\n✅ Significance results saved to artifacts/significance_results.csv")
