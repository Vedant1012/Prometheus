import torch
import numpy as np
import pandas as pd
import os
import sys
from tqdm import tqdm
from sentence_transformers import util

# --- Import System Modules ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.environments.slate_env import SlateRecSimEnvironment
from src.utils.candidate_generators import (
    get_precision_recommendations, 
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings
)

# --- CONFIG ---
NUM_TEST_USERS = 100
SLATE_SIZE = 10
NUM_CANDIDATES = 40
MMR_LAMBDA = 0.5 

def mmr_selection(candidate_embs, user_profile, k=10, lambda_param=0.5):
    relevance_scores = util.cos_sim(user_profile, candidate_embs)[0]
    selected_indices = []
    candidate_indices = list(range(candidate_embs.shape[0]))
    
    for _ in range(k):
        best_score = -float('inf')
        best_idx = -1
        for i in candidate_indices:
            rel = relevance_scores[i].item()
            if not selected_indices:
                div = 0.0
            else:
                selected_embs = candidate_embs[selected_indices]
                target_emb = candidate_embs[i].unsqueeze(0)
                div = torch.max(util.cos_sim(target_emb, selected_embs)).item()
            
            mmr_score = lambda_param * rel - (1 - lambda_param) * div
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i
        
        if best_idx != -1:
            selected_indices.append(best_idx)
            candidate_indices.remove(best_idx)
    return selected_indices

def calculate_metrics(slate_emb_tensor, user_history_embs):
    if len(user_history_embs) > 0:
        user_profile = torch.mean(torch.stack(user_history_embs), dim=0).unsqueeze(0)
        relevance = torch.mean(util.cos_sim(user_profile, slate_emb_tensor)).item()
    else:
        relevance = 0.0
    
    sim_matrix = util.cos_sim(slate_emb_tensor, slate_emb_tensor)
    n = slate_emb_tensor.shape[0]
    if n > 1:
        triu_indices = torch.triu_indices(n, n, offset=1)
        avg_sim = torch.mean(sim_matrix[triu_indices[0], triu_indices[1]]).item()
        diversity = 1.0 - avg_sim
    else:
        diversity = 0.0
    return relevance, diversity

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()
    sbert_map_gpu = {k: v.to(device) for k, v in sbert_map.items()}
    
    try:
        results_df = pd.read_csv('artifacts/results/final_kdd_metrics.csv')
        print("Loaded existing results.")
    except:
        results_df = pd.DataFrame(columns=['Model', 'Relevance', 'Diversity'])

    print(f"\n--- Running Experiment 2: BC + MMR (Lambda={MMR_LAMBDA}) ---")
    test_user_ids = env.train_df['userId'].unique()[:NUM_TEST_USERS]
    total_relevance = []
    total_diversity = []
    
    for uid in tqdm(test_user_ids):
        user_hist = env.train_df[env.train_df['userId'] == uid]['movieId'].tolist()
        hist_embs = [sbert_map_gpu[mid] for mid in user_hist if mid in sbert_map_gpu]
        if not hist_embs: continue
        user_profile = torch.mean(torch.stack(hist_embs), dim=0).unsqueeze(0)

        prec = get_precision_recommendations(uid, n=20)
        disc = get_discovery_recommendations(user_hist, n=20)
        pool = prec + disc
        if len(pool) < NUM_CANDIDATES: pool.extend(prec[:NUM_CANDIDATES-len(pool)])
        
        cand_embs_list = []
        for mid in pool:
            if mid in sbert_map_gpu:
                cand_embs_list.append(sbert_map_gpu[mid])
        
        if len(cand_embs_list) < SLATE_SIZE: continue
        cand_tensor = torch.stack(cand_embs_list)
        
        selected_indices = mmr_selection(cand_tensor, user_profile, k=SLATE_SIZE, lambda_param=MMR_LAMBDA)
        chosen_embs = cand_tensor[selected_indices]
        
        rel, div = calculate_metrics(chosen_embs, hist_embs)
        total_relevance.append(rel)
        total_diversity.append(div)
        
    avg_rel = np.mean(total_relevance)
    avg_div = np.mean(total_diversity)
    
    print(f"BC + MMR Results: Rel={avg_rel:.4f}, Div={avg_div:.4f}")
    
    new_row = pd.DataFrame({'Model': [f'BC + MMR (Lambda={MMR_LAMBDA})'], 'Relevance': [avg_rel], 'Diversity': [avg_div]})
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    results_df.to_csv('artifacts/results/final_kdd_metrics_with_mmr.csv', index=False)
    print("\n✅ Saved updated results.")
    print(results_df)
