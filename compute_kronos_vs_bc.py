import os, sys, joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.getcwd())
from src.environments.slate_env import SlateRecSimEnvironment, UserState as UserState25M
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import (
    get_precision_recommendations as bpr_fn,
    get_discovery_recommendations as sbert_fn
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM = 389, 384, 256
NUM_CANDIDATES, SLATE_SIZE = 40, 10
INPUT_DIM = STATE_SIZE + EMBEDDING_DIM

class BCModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(INPUT_DIM, HIDDEN_DIM, batch_first=True)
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
        "lstm.bias_hh":   "lstm.bias_hh_l0"
    }
    return {remap.get(k, k): v for k, v in sd.items()}

def ndcg_at_k(slate_ids, positives, k=10):
    dcg, idcg = 0.0, 0.0
    for i, mid in enumerate(slate_ids[:k]):
        if mid in positives: dcg += 1.0 / np.log2(i + 2)
    for i in range(min(len(positives), k)): idcg += 1.0 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def build_pool(uid, user_hist, movie_emb):
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen: seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    def _get_emb(mid):
        v = movie_emb.get(mid, np.zeros(EMBEDDING_DIM))
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    return pool, torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))

def main():
    print("Loading ML-25M environment...")
    env = SlateRecSimEnvironment()
    movie_emb = {
        k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
        for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()
    }
    positives = (
        env.test_df[env.test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"].apply(set).to_dict()
    )

    # --- Load Kronos Full scores (sorted by episode for seed alignment) ---
    df = pd.read_csv("artifacts/per_episode_scores.csv")
    kronos_rows = (
        df[(df["dataset"] == "ML-25M") & (df["model"] == "Kronos Full")]
        .sort_values("episode")
        .head(1000)
    )
    kronos_ndcgs = kronos_rows["ndcg"].values
    print(f"Kronos Full episodes loaded: {len(kronos_ndcgs)}")

    # --- Compute BC scores using same seed=42 user sequence ---
    print("Computing BC Baseline NDCG (same seed=42 user sequence)...")
    model = BCModel().to(DEVICE)
    # UPDATED PATH: as explicitly used in evaluate_kronos_all.py for ML-25M BC Baseline
    ckpt = "artifacts/models_act2/bc_baseline_agent_25m.pth"
    
    print(f"Using BC checkpoint: {ckpt}")
    model.load_state_dict(
        remap_lstm_keys(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    )
    model.eval()

    bc_ndcgs = []
    rng = np.random.default_rng(seed=42)
    for _ in tqdm(range(1000), desc="BC Baseline"):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist:
            bc_ndcgs.append(0.0)
            continue
        pool_ids, cand_embs = build_pool(uid, user_hist, movie_emb)
        so = UserState25M(uid)
        so.rating_count      = len(user_hist)
        so.avg_rating        = float(user_data["rating"].mean())
        # The environment code we checked earlier sets these to defaults in the eval loop
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = user_hist[-5:]
        
        state_t = torch.FloatTensor(
            state_to_vector(so, env)
        ).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            scores = model(state_t, cand_embs.unsqueeze(0).to(DEVICE))[0]
            slate  = [
                pool_ids[i]
                for i in scores.topk(SLATE_SIZE).indices.cpu().tolist()
                if i < len(pool_ids)
            ]
        bc_ndcgs.append(ndcg_at_k(slate, positives.get(uid, set())))

    bc_ndcgs = np.array(bc_ndcgs)

    # --- Wilcoxon Test ---
    stat, p = stats.wilcoxon(kronos_ndcgs, bc_ndcgs)
    p_bonf  = min(p * 80, 1.0)

    print(f"\nWILCOXON TEST (Paired, n=1000, Bonferroni n=80)")
    print(f"Kronos Full  NDCG@10 mean : {np.mean(kronos_ndcgs):.4f}")
    print(f"BC Baseline  NDCG@10 mean : {np.mean(bc_ndcgs):.4f}")
    print(f"p-value (raw)             : {p:.4e}")
    print(f"p-value (Bonferroni)      : {p_bonf:.4e}")
    print(f"Significant (p<0.05)      : {p_bonf < 0.05}")

if __name__ == "__main__":
    main()
