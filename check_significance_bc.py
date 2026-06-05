import os
import sys
import argparse
import joblib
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

# --- CONFIG ---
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
    remap = {"lstm.weight_ih":"lstm.weight_ih_l0","lstm.weight_hh":"lstm.weight_hh_l0","lstm.bias_ih":"lstm.bias_ih_l0","lstm.bias_hh":"lstm.bias_hh_l0"}
    return {remap.get(k, k): v for k, v in sd.items()}

def ndcg_at_k(slate_ids, positives, k=10):
    dcg, idcg = 0.0, 0.0
    for i, mid in enumerate(slate_ids[:k]):
        if mid in positives: dcg += 1.0 / np.log2(i + 2)
    for i in range(min(len(positives), k)): idcg += 1.0 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def build_pool(uid, user_hist, movie_embeddings, bpr_fn, sbert_fn):
    bpr_all = bpr_fn(uid, n=120) or []
    sbert_c = sbert_fn(user_hist[-5:], n=20) or []
    seen, pool = set(), []
    for mid in bpr_all[:20] + sbert_c + bpr_all[20:]:
        if mid not in seen: seen.add(mid); pool.append(mid)
        if len(pool) == NUM_CANDIDATES: break
    while len(pool) < NUM_CANDIDATES and pool: pool.append(pool[0])
    def _get_emb(mid):
        v = movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM))
        return v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32)
    return pool, torch.FloatTensor(np.stack([_get_emb(mid) for mid in pool]))

def main():
    print("Loading ML-25M Environment...")
    env = SlateRecSimEnvironment()
    movie_emb = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
                 for k, v in joblib.load("artifacts/movie_embeddings.pkl").items()}
    from src.utils.candidate_generators import get_precision_recommendations as bpr_fn, get_discovery_recommendations as sbert_fn
    positives = env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["movieId"].apply(set).to_dict()

    print("Collecting BC Baseline scores (ML-25M)...")
    model = BCModel().to(DEVICE)
    ckpt = "artifacts/models_act1/bc_baseline_agent.pth"
    model.load_state_dict(remap_lstm_keys(torch.load(ckpt, map_location=DEVICE, weights_only=True)))
    model.eval()

    bc_ndcgs = []
    rng = np.random.default_rng(seed=42)
    for _ in tqdm(range(1000)):
        uid = int(rng.choice(env.valid_user_ids))
        user_data = env.train_df[env.train_df["userId"] == uid].sort_values("timestamp")
        user_hist = user_data["movieId"].tolist()
        if not user_hist: bc_ndcgs.append(0.0); continue
        pool_ids, cand_embs = build_pool(uid, user_hist, movie_emb, bpr_fn, sbert_fn)
        so = UserState25M(uid)
        so.rating_count, so.avg_rating, so.recent_history_ids = len(user_hist), float(user_data["rating"].mean()), user_hist[-5:]
        state_t = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            scores = model(state_t, cand_embs.unsqueeze(0).to(DEVICE))[0]
            slate = [pool_ids[i] for i in scores.topk(SLATE_SIZE).indices.cpu().tolist() if i < len(pool_ids)]
        bc_ndcgs.append(ndcg_at_k(slate, positives.get(uid, set())))

    print("Loading Kronos Full scores from existing CSV...")
    df = pd.read_csv("artifacts/per_episode_scores.csv")
    kronos_ndcgs = df[(df["dataset"]=="ML-25M") & (df["model"]=="Kronos Full")]["ndcg"].values[:1000]

    stat, p = stats.wilcoxon(kronos_ndcgs, bc_ndcgs)
    p_bonf = min(p * 80, 1.0)
    print(f"\nWILCOXON TEST (Paired, n=1000 users)")
    print(f"Kronos Full NDCG Mean: {np.mean(kronos_ndcgs):.4f}")
    print(f"BC Baseline NDCG Mean: {np.mean(bc_ndcgs):.4f}")
    print(f"p-value (raw)        : {p:.4e}")
    print(f"p-value (bonferroni) : {p_bonf:.4e}")

if __name__ == "__main__":
    main()
