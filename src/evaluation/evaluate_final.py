import torch
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from sentence_transformers import util

# --- Import System Modules ---
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import (
    get_precision_recommendations, 
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings
)
from train_composition_agent import state_to_vector

# --- CONFIG ---
NUM_TEST_USERS = 100 # Eval sample size
SLATE_SIZE = 10
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
NUM_CANDIDATES = 40

# Paths
BC_PATH = 'artifacts/models_act2/bc_baseline_agent.pth'
KRONOS_PATH = 'artifacts/models_act3_kronos/generator_kronos_episode_20000.pth'

def calculate_metrics(slate_emb_tensor, user_history_embs):
    """
    Computes Relevance (Similarity to History) and Diversity (Intra-List Distance).
    """
    # 1. Relevance: Mean Cosine Sim between Slate Items and User History Mean
    if len(user_history_embs) > 0:
        user_profile = torch.mean(torch.stack(user_history_embs), dim=0).unsqueeze(0) # (1, Dim)
        # slate_emb_tensor is (Slate_Size, Dim)
        relevance_scores = util.cos_sim(user_profile, slate_emb_tensor)
        relevance = torch.mean(relevance_scores).item()
    else:
        relevance = 0.0

    # 2. Diversity: Mean Dissimilarity (1 - CosineSim) between all pairs in slate
    # Calculate similarity matrix (Slate, Slate)
    sim_matrix = util.cos_sim(slate_emb_tensor, slate_emb_tensor)
    
    # We want the average of the upper triangle (excluding diagonal)
    n = slate_emb_tensor.shape[0]
    if n > 1:
        triu_indices = torch.triu_indices(n, n, offset=1)
        pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
        avg_sim = torch.mean(pairwise_sims).item()
        diversity = 1.0 - avg_sim
    else:
        diversity = 0.0
        
    return relevance, diversity

def evaluate_agent(agent, env, name, sbert_map, device):
    print(f"\n--- Evaluating {name} ---")
    agent.eval()
    
    total_relevance = []
    total_diversity = []
    
    # Use a fixed set of users for fair comparison
    test_user_ids = env.train_df['userId'].unique()[:NUM_TEST_USERS]
    
    for uid in tqdm(test_user_ids):
        # Reset Env to specific user
        user_hist = env.train_df[env.train_df['userId'] == uid]['movieId'].tolist()
        state_obj = UserState(user_id=uid)
        state_obj.rating_count = len(user_hist)
        state_obj.recent_history_ids = user_hist[-5:] if len(user_hist) > 5 else user_hist
        state_vec = state_to_vector(state_obj, env)
        
        # Get Candidates (Same logic as training)
        prec_cands = get_precision_recommendations(uid, n=20)
        disc_cands = get_discovery_recommendations(user_hist, n=20)
        pool = prec_cands + disc_cands
        if len(pool) < NUM_CANDIDATES:
             pool.extend(prec_cands[:NUM_CANDIDATES - len(pool)])
        
        # Embed Candidates
        cand_embs_list = []
        valid_pool = []
        for mid in pool:
            if mid in sbert_map:
                cand_embs_list.append(sbert_map[mid])
                valid_pool.append(mid)
        
        if not cand_embs_list: continue
        
        cand_tensor = torch.stack(cand_embs_list).unsqueeze(0).to(device) # (1, Num, Dim)
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(device)
        
        # Agent Action
        with torch.no_grad():
            action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
        
        # Extract chosen embeddings
        chosen_indices = action_indices[0].cpu().numpy()
        chosen_embs = cand_tensor[0, chosen_indices] # (Slate, Dim)
        
        # Get History Embeddings for Metric Calc
        hist_embs = [sbert_map[mid].to(device) for mid in user_hist if mid in sbert_map]
        
        # Calculate Metrics
        rel, div = calculate_metrics(chosen_embs, hist_embs)
        total_relevance.append(rel)
        total_diversity.append(div)
        
    avg_rel = np.mean(total_relevance)
    avg_div = np.mean(total_diversity)
    
    print(f"Results for {name}:")
    print(f"  Relevance: {avg_rel:.4f}")
    print(f"  Diversity: {avg_div:.4f}")
    
    return avg_rel, avg_div

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Environment
    env = SlateRecSimEnvironment()
    
    # Load SBERT Resources (using optimized loader)
    # Returns: model, map, ids, tensor
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()
    
    # Move sbert map to GPU for fast eval
    sbert_map_gpu = {k: v.to(device) for k, v in sbert_map.items()}

    # 1. Load BC Agent
    print("Loading BC Agent...")
    bc_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    bc_agent.load_state_dict(torch.load(BC_PATH, map_location=device))
    
    # 2. Load Kronos Agent
    print("Loading Kronos Agent...")
    kronos_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    kronos_agent.load_state_dict(torch.load(KRONOS_PATH, map_location=device))
    
    # 3. Evaluate
    bc_rel, bc_div = evaluate_agent(bc_agent, env, "Behavioral Cloning (Baseline)", sbert_map_gpu, device)
    k_rel, k_div = evaluate_agent(kronos_agent, env, "Kronos (Ours)", sbert_map_gpu, device)
    
    # 4. Save Final CSV
    results_df = pd.DataFrame({
        'Model': ['BC Baseline', 'Kronos (Ours)'],
        'Relevance': [bc_rel, k_rel],
        'Diversity': [bc_div, k_div]
    })
    
    out_path = 'artifacts/results/final_kdd_metrics.csv'
    if not os.path.exists('artifacts/results'):
        os.makedirs('artifacts/results')
    results_df.to_csv(out_path, index=False)
    print(f"\n✅ Final Results saved to {out_path}")
    print(results_df)
