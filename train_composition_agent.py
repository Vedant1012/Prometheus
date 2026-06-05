# project_prometheus/train_composition_agent.py

import torch
import pandas as pd
import os
from collections import deque
import numpy as np
from tqdm import tqdm

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.agents.composition_agent import CompositionAgent
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations

# --- 1. SETUP & CONFIGURATION ---
STATE_SIZE = 389 # 5 scalar features + 384 embedding dimension
ACTION_SIZE = 11 # Actions 0-10, representing the number of discovery items

# # --- Training Hyperparameters ---
# NUM_EPISODES = 10000
# MAX_STEPS_PER_EPISODE = 20
# LEARNING_RATE = 1e-4
# GAMMA = 0.99

# # --- File Paths ---
# MODEL_SAVE_DIR = 'artifacts/models_act1'
# RESULTS_CSV_PATH = 'results/training_results_act1.csv'
# SAVE_EVERY = 1000

# --- Training Hyperparameters ---
NUM_EPISODES = 10000
MAX_STEPS_PER_EPISODE = 20
# --- MODIFIED: Use the winning hyperparameters from our tuning ---
LEARNING_RATE = 0.0001 # Was 1e-4, which is the same, but let's be explicit
GAMMA = 0.98         # Was 0.99
# --- END MODIFICATION ---

# --- File Paths ---
# --- MODIFIED: Let's save these results to new files to be clear ---
MODEL_SAVE_DIR = 'artifacts/models_act1_optimized'
RESULTS_CSV_PATH = 'results/training_results_act1_optimized.csv'
# --- END MODIFICATION ---
SAVE_EVERY = 1000

# This is the validated state conversion function from Project Alpha
def state_to_vector(state_obj, env):
    """Converts a UserState object into a normalized numpy array."""
    # NOTE: Normalization stats would ideally be stored. For this project, we'll
    # use a simplified direct mapping as the scale differences are not extreme.
    norm_rating_count = state_obj.rating_count / 2000.0 # Approximate normalization
    norm_avg_rating = state_obj.avg_rating / 5.0
    norm_session_length = state_obj.session_length / env.max_steps
    
    scalar_features = [
        norm_rating_count,
        norm_session_length,
        state_obj.time_since_last,
        state_obj.genre_diversity,
        norm_avg_rating,
    ]
    
    history_embedding = np.zeros(env.embedding_dim)
    if state_obj.recent_history_ids:
        embeddings_to_avg = [env.movie_embeddings[movie_id] for movie_id in state_obj.recent_history_ids if movie_id in env.movie_embeddings]
        if embeddings_to_avg:
            history_embedding = np.mean(embeddings_to_avg, axis=0)
            
    return np.concatenate([scalar_features, history_embedding]).astype(np.float32)


# --- 2. MAIN TRAINING SCRIPT ---
if __name__ == "__main__":
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)
        
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    env = SlateRecSimEnvironment()
    agent = CompositionAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE, device=device, learning_rate=LEARNING_RATE, gamma=GAMMA)

    print("Starting the training process for the Composition Agent (Act 1)...")
    
    scores_window = deque(maxlen=100)
    all_scores = []

    for episode in range(1, NUM_EPISODES + 1):
        state_obj = env.reset()
        total_reward = 0
        
        # Get the user's full rating history for the discovery tool
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()

        for step in range(MAX_STEPS_PER_EPISODE):
            state_vector = state_to_vector(state_obj, env)
            
            # --- CORE LOGIC OF THE COMPOSITION AGENT ---
            # 1. Agent chooses a composition ratio (action 0-10)
            num_discovery_items = agent.choose_action(state_vector)
            num_precision_items = 10 - num_discovery_items

            # 2. Generate candidate pools
            precision_candidates = get_precision_recommendations(state_obj.user_id, n=num_precision_items)
            discovery_candidates = get_discovery_recommendations(user_history_ids, n=num_discovery_items)
            
            # 3. Construct the final slate
            # A simple concatenation is a good starting point.
            action_slate = []
            if num_precision_items > 0 and precision_candidates:
                action_slate.extend(precision_candidates[:num_precision_items])
            if num_discovery_items > 0 and discovery_candidates:
                action_slate.extend(discovery_candidates[:num_discovery_items])

            # Ensure slate is exactly 10 items, pad with precision if needed
            if len(action_slate) < 10:
                padding_needed = 10 - len(action_slate)
                padding_recs = get_precision_recommendations(state_obj.user_id, n=10+padding_needed)
                action_slate.extend([rec for rec in padding_recs if rec not in action_slate][:padding_needed])
            
            # 4. Take a step in the environment with the composed slate
            next_state_obj, reward, done = env.step(action_slate)
            next_state_vector = state_to_vector(next_state_obj, env)

            # 5. Agent learns from the experience
            agent.remember(state_vector, num_discovery_items, reward, next_state_vector, done)
            agent.learn()
            
            state_obj = next_state_obj
            total_reward += reward
            
            if done:
                break
        
        scores_window.append(total_reward)
        all_scores.append(total_reward)
        
        average_score = np.mean(scores_window)
        print(f"\rEpisode {episode}/{NUM_EPISODES} | Total Reward: {total_reward:.2f} | Average Score (last 100): {average_score:.2f}", end="")
        if episode % 100 == 0:
            print() # Newline every 100 episodes

        if episode % SAVE_EVERY == 0:
            model_path = os.path.join(MODEL_SAVE_DIR, f'composition_agent_episode_{episode}.pth')
            torch.save(agent.q_network.state_dict(), model_path)
            print(f"\n--- Model checkpoint saved to {model_path} ---")

    print("\nTraining finished. Saving results...")
    results_df = pd.DataFrame({'episode': range(1, NUM_EPISODES + 1), 'total_reward': all_scores})
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Results saved to {RESULTS_CSV_PATH}")