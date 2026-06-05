import torch
import sys
import os
import pandas as pd
from tqdm import tqdm

# Setup Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations, _load_sbert_model_and_embeddings

# --- CONFIG ---
NUM_TEST_USERS = 1000
NUM_CANDIDATES = 40
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
BC_PATH = 'artifacts/models_act2/bc_baseline_agent.pth'
KRONOS_PATH = 'artifacts/models_act3_kronos/generator_kronos_episode_20000.pth'

def run_coverage_analysis():
    print("Loading Environment & SBERT...")
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()
    test_users = env.train_df['userId'].unique()[:NUM_TEST_USERS]
    
    # --- FIX: Calculate Catalog Size Directly ---
    total_catalog_size = len(env.train_df['movieId'].unique())
    
    print("Loading Agents...")
    bc_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    bc_agent.load_state_dict(torch.load(BC_PATH, map_location=DEVICE))
    bc_agent.eval()
    
    kronos_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    kronos_agent.load_state_dict(torch.load(KRONOS_PATH, map_location=DEVICE))
    kronos_agent.eval()
    
    def calculate_coverage(agent, name):
        unique_items = set()
        for uid in tqdm(test_users, desc=f"Evaluating {name}"):
            # Build State
            user_hist = env.train_df[env.train_df['userId'] == uid]['movieId'].tolist()
            state_obj = UserState(user_id=uid)
            state_obj.rating_count = len(user_hist)
            state_obj.recent_history_ids = user_hist[-5:] if len(user_hist) > 5 else user_hist
            state_vec = state_to_vector(state_obj, env)
            
            # Build Pool
            prec = get_precision_recommendations(uid, n=20)
            disc = get_discovery_recommendations(user_hist, n=20)
            pool = prec + disc
            if len(pool) < NUM_CANDIDATES: pool.extend(prec[:NUM_CANDIDATES-len(pool)])
            raw_pool = pool[:NUM_CANDIDATES]
            
            # Match Embeddings to IDs (Fix)
            valid_pool = []
            cand_embs = []
            for mid in raw_pool:
                if mid in sbert_map:
                    cand_embs.append(sbert_map[mid])
                    valid_pool.append(mid)
            
            if not cand_embs: continue
            
            cand_tensor = torch.stack(cand_embs).unsqueeze(0).to(DEVICE)
            state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
            
            chosen_indices = action_indices[0].cpu().numpy()
            for idx in chosen_indices:
                if idx < len(valid_pool):
                    unique_items.add(valid_pool[idx])
                    
        return len(unique_items), len(unique_items) / total_catalog_size

    bc_count, bc_cov = calculate_coverage(bc_agent, "BC Baseline")
    kronos_count, kronos_cov = calculate_coverage(kronos_agent, "Kronos")
    
    print("\n" + "="*40)
    print("CATALOG COVERAGE RESULTS")
    print("="*40)
    print(f"Total Catalog Size: {total_catalog_size}")
    print(f"BC Baseline: {bc_count} unique items ({bc_cov:.2%})")
    print(f"Kronos:      {kronos_count} unique items ({kronos_cov:.2%})")
    print("="*40)

if __name__ == "__main__":
    run_coverage_analysis()
