import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path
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
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
NUM_CANDIDATES = 40
BC_PATH = 'artifacts/models_act2/bc_baseline_agent.pth'
KRONOS_PATH = 'artifacts/models_act3_kronos/generator_kronos_episode_20000.pth'

# --- 1. Load Movie Titles ---
def load_movie_titles():
    # Try multiple common paths for MovieLens data
    paths = [
        'data/ml-25m/movies.csv',
        'data/movies.csv',
        'artifacts/movies.csv',
        'movies.csv'
    ]
    movies_df = None
    for p in paths:
        if os.path.exists(p):
            print(f"Loading movie titles from {p}...")
            movies_df = pd.read_csv(p)
            break
    
    if movies_df is None:
        print("⚠️ Could not find movies.csv. Titles will be displayed as IDs.")
        return {}
        
    return pd.Series(movies_df.title.values, index=movies_df.movieId).to_dict()

# --- 2. Generate Comparison Slate ---
def generate_slate(agent, user_id, env, sbert_map, device):
    agent.eval()
    
    # Construct State
    user_hist = env.train_df[env.train_df['userId'] == user_id]['movieId'].tolist()
    state_obj = UserState(user_id=user_id)
    state_obj.rating_count = len(user_hist)
    state_obj.recent_history_ids = user_hist[-5:] if len(user_hist) > 5 else user_hist
    state_vec = state_to_vector(state_obj, env)
    
    # Candidates
    prec = get_precision_recommendations(user_id, n=20)
    disc = get_discovery_recommendations(user_hist, n=20)
    pool = prec + disc
    if len(pool) < NUM_CANDIDATES: pool.extend(prec[:NUM_CANDIDATES-len(pool)])
    
    # Embed
    cand_embs = []
    valid_pool = []
    for mid in pool:
        if mid in sbert_map:
            cand_embs.append(sbert_map[mid])
            valid_pool.append(mid)
            
    if not cand_embs: return []
    
    cand_tensor = torch.stack(cand_embs).unsqueeze(0).to(device)
    state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(device)
    
    with torch.no_grad():
        action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
        
    chosen_indices = action_indices[0].cpu().numpy()
    chosen_ids = [valid_pool[i] for i in chosen_indices]
    
    return chosen_ids

# --- MAIN ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Resources
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()
    sbert_map_gpu = {k: v.to(device) for k, v in sbert_map.items()}
    title_map = load_movie_titles()
    
    # Load Models
    print("Loading BC Agent...")
    bc_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    bc_agent.load_state_dict(torch.load(BC_PATH, map_location=device))
    
    print("Loading Kronos Agent...")
    kronos_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    kronos_agent.load_state_dict(torch.load(KRONOS_PATH, map_location=device))
    
    # --- VISUALIZATION 1: Slate Comparison Table ---
    # We pick User 10 (or similar) who usually has a clear preference history
    sample_users = env.train_df['userId'].unique()
    user_id = sample_users[10] 

    print(f"\nGenerating comparison for User {user_id}...")
    
    bc_slate = generate_slate(bc_agent, user_id, env, sbert_map_gpu, device)
    kronos_slate = generate_slate(kronos_agent, user_id, env, sbert_map_gpu, device)
    
    print(f"\n{'='*95}")
    print(f"{'BC BASELINE (Imitation)':<45} | {'KRONOS (Diversity-Aware)':<45}")
    print(f"{'='*95}")
    
    for i in range(len(bc_slate)):
        bc_title = title_map.get(bc_slate[i], str(bc_slate[i]))[:43]
        k_title = title_map.get(kronos_slate[i], str(kronos_slate[i]))[:43]
        print(f"{bc_title:<45} | {k_title:<45}")
    print(f"{'='*95}")
    
    # --- VISUALIZATION 2: Results Plot ---
    # Using your actual results from previous step
    metrics = {
        'BC Baseline': {'Relevance': 0.8077, 'Diversity': 0.2740},
        'Kronos':      {'Relevance': 0.7515, 'Diversity': 0.3710}
    }
    
    labels = list(metrics.keys())
    rel_vals = [metrics[l]['Relevance'] for l in labels]
    div_vals = [metrics[l]['Diversity'] for l in labels]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, rel_vals, width, label='Relevance', color='#1f77b4')
    rects2 = ax.bar(x + width/2, div_vals, width, label='Diversity', color='#2ca02c')
    
    ax.set_ylabel('Score')
    ax.set_title('Performance Comparison: BC vs. Kronos (MovieLens-25M)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='upper right')
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)
    
    if not os.path.exists('artifacts/results'):
        os.makedirs('artifacts/results')
        
    out_img = 'artifacts/results/results_chart.png'
    plt.savefig(out_img, dpi=300)
    print(f"\n✅ Results chart saved to {out_img}")
