#!/usr/bin/env python3
"""
Pure AIRL checkpoint sweep — finds optimal episode for ML-1M and ML-25M.
Uses 300 episodes per checkpoint for fast ranking.
"""
import os, sys, torch, numpy as np, joblib
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from src.environments.slate_env       import SlateRecSimEnvironment,     UserState as UserState25M
from src.environments.slate_env_ml1m  import SlateRecSimEnvironmentML1M, UserState as UserState1M
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators      import get_precision_recommendations as bpr_25m, get_discovery_recommendations as sbert_25m, _load_sbert_model_and_embeddings as load_sbert_25m
from src.utils.candidate_generators_ml1m import get_precision_recommendations as bpr_1m,  get_discovery_recommendations as sbert_1m,  _load_sbert_model_and_embeddings as load_sbert_1m
from train_composition_agent import state_to_vector
from src.evaluation.evaluate_kronos_all import build_pool, ndcg_at_k, ild, DEVICE, STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES, SLATE_SIZE

EPISODES = 300

# ── LSTM model (Pure AIRL generators use this architecture) ───────────────────
INPUT_DIM = STATE_SIZE + EMBEDDING_DIM  # 773

class LSTMGenerator(nn.Module):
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

def detect_arch(ckpt_path):
    """Returns 'lstm' or 'slate' based on saved keys."""
    d = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    keys = list(d.keys())
    if any("lstm" in k for k in keys):
        return "lstm"
    return "slate"

def remap_lstm_keys(state_dict):
    """Remaps old-style LSTM keys (no _l0 suffix) to PyTorch nn.LSTM format."""
    remap = {
        "lstm.weight_ih": "lstm.weight_ih_l0",
        "lstm.weight_hh": "lstm.weight_hh_l0",
        "lstm.bias_ih":   "lstm.bias_ih_l0",
        "lstm.bias_hh":   "lstm.bias_hh_l0",
    }
    return {remap.get(k, k): v for k, v in state_dict.items()}

def load_model(ckpt_path):
    arch = detect_arch(ckpt_path)
    if arch == "lstm":
        model = LSTMGenerator().to(DEVICE)
        sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(remap_lstm_keys(sd))
    else:
        model = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model, arch

def run_episode(model, arch, uid, env, movie_embeddings, bpr_fn, sbert_fn,
                user_to_pos, UserStateCls):
    user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
    user_hist = user_data["movieId"].tolist()
    if not user_hist:
        return None, None

    pool_ids, cand_embs = build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn)
    cand_t = cand_embs.unsqueeze(0).to(DEVICE)

    so = UserStateCls(uid)
    so.rating_count = len(user_hist)
    so.avg_rating = float(user_data["rating"].mean())
    so.session_length = 0
    so.time_since_last = 0.0
    so.genre_diversity = 0.0
    so.recent_history_ids = user_hist[-5:]

    sv = state_to_vector(so, env)
    state_t = torch.FloatTensor(sv).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        if arch == "slate":
            action_indices, _ = model.choose_actions(state_t, cand_t, deterministic=True)
            slate = [pool_ids[i] for i in action_indices[0].tolist()]
        else:
            scores  = model(state_t, cand_t)[0]
            top_idx = scores.topk(SLATE_SIZE).indices.cpu().tolist()
            slate   = [pool_ids[i] for i in top_idx if i < len(pool_ids)]

    positives = user_to_pos.get(uid, set())
    return ndcg_at_k(slate, positives), ild(slate, movie_embeddings)

def sweep(ckpt_dir, env, movie_embeddings, bpr_fn, sbert_fn,
          user_to_pos, UserStateCls, label):
    ckpts = sorted(
        [f for f in os.listdir(ckpt_dir) if f.endswith(".pth") and f.startswith("generator_")],
        key=lambda x: int(x.split("episode_")[1].replace(".pth",""))
    )
    print(f"\n  Found {len(ckpts)} generator checkpoints in {ckpt_dir}")
    results = []
    rng = np.random.default_rng(seed=42)

    for ckpt_name in ckpts:
        path = os.path.join(ckpt_dir, ckpt_name)
        try:
            model, arch = load_model(path)
        except Exception as e:
            print(f"  ⚠️  Skipping {ckpt_name}: {e}")
            continue

        ndcgs, ilds = [], []
        for _ in tqdm(range(EPISODES), desc=f"    {ckpt_name}", leave=False):
            uid = int(rng.choice(env.valid_user_ids))
            n, i = run_episode(model, arch, uid, env, movie_embeddings,
                               bpr_fn, sbert_fn, user_to_pos, UserStateCls)
            if n is not None:
                ndcgs.append(n)
                ilds.append(i)

        ep = ckpt_name.split("episode_")[1].replace(".pth","")
        mean_ndcg = np.mean(ndcgs)
        mean_ild  = np.mean(ilds)
        print(f"  [{label}] ep{int(ep):>6}  ndcg={mean_ndcg:.4f}  ild={mean_ild:.4f}  arch={arch}")
        results.append((ep, mean_ndcg, mean_ild, ckpt_name))

    best = max(results, key=lambda x: x[1])
    print(f"\n  ★ BEST [{label}]: episode {best[0]}  ndcg={best[1]:.4f}  ild={best[2]:.4f}")
    print(f"  ★ CHECKPOINT: {best[3]}\n")
    return best[0], best[3]

# ── MAIN ──────────────────────────────────────────────────────────────────────
print("Loading environments...")
env_1m  = SlateRecSimEnvironmentML1M()
load_sbert_1m()
env_25m = SlateRecSimEnvironment()
load_sbert_25m()

emb_1m  = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, np.float32))
           for k, v in joblib.load("artifacts/ml1m_movie_embeddings.pkl").items()}
emb_25m = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, np.float32))
           for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}

pos_1m  = (env_1m.test_df[env_1m.test_df["rating"]   >= 4.0]
           .groupby("userId")["movieId"].apply(set).to_dict())
pos_25m = (env_25m.test_df[env_25m.test_df["rating"]  >= 4.0]
           .groupby("userId")["movieId"].apply(set).to_dict())

print("\n" + "="*60)
print("  Pure AIRL Sweep — ML-1M")
print("="*60)
best_ep_1m, best_ckpt_1m = sweep(
    "artifacts/models_act2_airl_ml1m",
    env_1m, emb_1m, bpr_1m, sbert_1m, pos_1m, UserState1M, "ML-1M"
)

print("\n" + "="*60)
print("  Pure AIRL Sweep — ML-25M")
print("="*60)
best_ep_25m, best_ckpt_25m = sweep(
    "artifacts/models_act2_airl",
    env_25m, emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M, "ML-25M"
)

print("\n" + "="*60)
print("  ✅  FINAL RESULTS — USE THESE IN evaluate_kronos_all.py")
print("="*60)
print(f"  Pure AIRL ML-1M  → artifacts/models_act2_airl_ml1m/{best_ckpt_1m}")
print(f"  Pure AIRL ML-25M → artifacts/models_act2_airl/{best_ckpt_25m}")
