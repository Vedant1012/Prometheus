import pandas as pd
import numpy as np
import joblib
import torch
from scipy.stats import wilcoxon

# Load the ILD metric
import sys
import os
sys.path.append(os.path.abspath('.'))

def ild(slate, movie_embeddings):
    vectors = [movie_embeddings[m] for m in slate if m in movie_embeddings]
    if len(vectors) < 2: return 0.0
    import itertools
    pairs = list(itertools.combinations(vectors, 2))
    dists = []
    for u, v in pairs:
        u_norm = u / np.linalg.norm(u) if np.linalg.norm(u) > 0 else u
        v_norm = v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v
        cos_sim = np.dot(u_norm, v_norm)
        dists.append(1.0 - cos_sim)
    return float(np.mean(dists))

# Load data
embs_raw = joblib.load('artifacts/movie_embeddings.pkl')
movie_embeddings = {
    k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v))
    for k, v in embs_raw.items()
}

df = pd.read_csv('artifacts/per_episode_slates_all.csv')

def get_ilds(model_name):
    sub = df[df['model'] == model_name].copy()
    sub['slate_list'] = sub['slate'].apply(lambda x: [int(i) for i in str(x).split('|')])
    # sort by userId to ensure paired test is correctly aligned
    sub = sub.sort_values('userId')
    return [ild(s, movie_embeddings) for s in sub['slate_list']]

print("Computing ILDs for ML-25M models...")
kronos_ilds = get_ilds('Kronos Full — ML-25M')
bc_ilds = get_ilds('BC Baseline — ML-25M')

# Verify matching lengths
assert len(kronos_ilds) == len(bc_ilds)

stat, p_raw = wilcoxon(kronos_ilds, bc_ilds)
p_corrected = min(p_raw * 80, 1.0)
print(f"p_raw={p_raw:.4f}, p_corrected={p_corrected:.4f}")
print(f"Mean ILD Kronos: {np.mean(kronos_ilds):.4f}")
print(f"Mean ILD BC      : {np.mean(bc_ilds):.4f}")
