import torch
import sys
import os
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

# Setup Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations, _load_sbert_model_and_embeddings

# --- CONFIG ---
NUM_TEST_USERS = 1000  # High number for stability
NUM_CANDIDATES = 40
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Path to the ABLATION model (Lambda=0)
ABLATION_PATH = 'artifacts/models_ablation_lambda0/generator_kronos_episode_10000.pth'

def calculate_ild(slate_embeddings):
    """Calculates Intra-List Diversity (1 - mean cosine similarity)."""
    if len(slate_embeddings) < 2: return 0.0
    sim_matrix = cosine_similarity(slate_embeddings)
    # Get upper triangle excluding diagonal
    upper_tri = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
    return 1.0 - np.mean(upper_tri)

def run_ablation_eval():
    print("Loading Environment & SBERT...")
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()
    test_users = env.train_df['userId'].unique()[:NUM_TEST_USERS]
    total_catalog_size = len(env.train_df['movieId'].unique())
    
    print(f"Loading Ablation Model from {ABLATION_PATH}...")
    agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    try:
        agent.load_state_dict(torch.load(ABLATION_PATH, map_location=DEVICE))
    except FileNotFoundError:
        print("Error: Model file not found. Did the training finish?")
        return
    agent.eval()
    
    total_relevance = []
    total_diversity = []
    unique_items = set()

    for uid in tqdm(test_users, desc="Evaluating Ablation Model"):
        # 1. Build State
        user_hist = env.train_df[env.train_df['userId'] == uid]['movieId'].tolist()
        state_obj = UserState(user_id=uid)
        state_obj.rating_count = len(user_hist)
        state_obj.recent_history_ids = user_hist[-5:] if len(user_hist) > 5 else user_hist
        state_vec = state_to_vector(state_obj, env)
        
        # 2. Get User Profile Embedding (average of history)
        hist_embs = [sbert_map[m] for m in user_hist if m in sbert_map]
        if not hist_embs: continue
        user_profile = np.mean([e.numpy() for e in hist_embs], axis=0).reshape(1, -1)

        # 3. Build Candidate Pool
        prec = get_precision_recommendations(uid, n=20)
        disc = get_discovery_recommendations(user_hist, n=20)
        pool = prec + disc
        if len(pool) < NUM_CANDIDATES: pool.extend(prec[:NUM_CANDIDATES-len(pool)])
        raw_pool = pool[:NUM_CANDIDATES]
        
        # 4. Align Embeddings
        valid_pool = []
        cand_embs_list = []
        for mid in raw_pool:
            if mid in sbert_map:
                cand_embs_list.append(sbert_map[mid])
                valid_pool.append(mid)
        
        if not cand_embs_list: continue
        
        cand_tensor = torch.stack(cand_embs_list).unsqueeze(0).to(DEVICE)
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
        
        # 5. Agent Action
        with torch.no_grad():
            action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
        
        chosen_indices = action_indices[0].cpu().numpy()
        
        # 6. Metrics
        slate_embs_np = []
        for idx in chosen_indices:
            if idx < len(valid_pool):
                mid = valid_pool[idx]
                unique_items.add(mid)
                slate_embs_np.append(cand_embs_list[idx].numpy())
        
        if len(slate_embs_np) > 0:
            # Relevance: Mean sim of slate items to user profile
            slate_matrix = np.array(slate_embs_np)
            relevance = np.mean(cosine_similarity(slate_matrix, user_profile))
            total_relevance.append(relevance)
            
            # Diversity
            div = calculate_ild(slate_matrix)
            total_diversity.append(div)

    # Results
    avg_rel = np.mean(total_relevance)
    avg_div = np.mean(total_diversity)
    coverage_pct = len(unique_items) / total_catalog_size

    print("\n" + "="*50)
    print("ABLATION RESULTS (Lambda=0.0)")
    print("="*50)
    print(f"Relevance: {avg_rel:.4f}")
    print(f"Diversity: {avg_div:.4f}")
    print(f"Coverage:  {len(unique_items)} items ({coverage_pct:.2%})")
    print("="*50)

if __name__ == "__main__":
    run_ablation_eval()
