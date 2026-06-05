import sys, os, joblib, torch
sys.path.insert(0, os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment, UserState as UserState25M
from evaluate_fullpop import evaluate_model
from src.utils.candidate_generators import get_precision_recommendations as bpr_25m, get_discovery_recommendations as sbert_25m, _load_sbert_model_and_embeddings as load_sbert_25m
import numpy as np

print("Setting up env...")
env_25m = SlateRecSimEnvironment()
load_sbert_25m()
movie_emb_25m_raw = joblib.load("artifacts/movie_embeddings.pkl")
movie_emb_25m = {
    k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v, dtype=np.float32))
    for k, v in movie_emb_25m_raw.items()
}
pos_25m = (
    env_25m.test_df[env_25m.test_df["rating"] >= 4.0]
    .groupby("userId")["movieId"].apply(set).to_dict()
)

print("Starting PDPP Eval...")
label = "PDPP — ML-25M"
mtype = "pdpp"
ckpt = "artifacts/pdpp_ml25m_best.pt"

if not os.path.exists(ckpt):
    print("CKPT MISSING")
    sys.exit(1)

res, _ = evaluate_model(label, mtype, ckpt, env_25m, movie_emb_25m, bpr_25m, sbert_25m, pos_25m, UserState25M)
print("FINAL PDPP RESULTS:", res)
