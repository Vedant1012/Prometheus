import torch
import joblib
import pandas as pd
from tqdm import tqdm
from scipy import stats
from src.environments.slate_env import SlateRecSimEnvironment, UserState as UserState25M
from src.imitation_learning.pdpp import PDPPModel
from src.utils.candidate_generators import get_precision_recommendations as bpr_25m, get_discovery_recommendations as sbert_25m, _load_sbert_model_and_embeddings as load_sbert_25m
import sys
import os
sys.path.insert(0, os.getcwd())
from evaluate_fullpop import evaluate_model

print("Loading ML-25M env and embeddings...")
env = SlateRecSimEnvironment()
load_sbert_25m()
movie_emb_raw = joblib.load("artifacts/movie_embeddings.pkl")
movie_emb = {k: v for k, v in movie_emb_raw.items()}
pos = (env.test_df[env.test_df["rating"] >= 4.0].groupby("userId")["movieId"].apply(set).to_dict())

label = "PDPP — ML-25M"
mtype = "pdpp"
ckpt = "artifacts/pdpp_ml25m_best.pt"
r, log = evaluate_model(label, mtype, ckpt, env, movie_emb, bpr_25m, sbert_25m, pos, UserState25M)
print("Results:", r)
