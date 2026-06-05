# project_prometheus/analyze_airl_policy.py

import torch
import numpy as np
import pandas as pd
import os
import joblib

# --- Import our custom modules ---
from src.environments.slate_env import UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. SETUP & CONFIGURATION ---
print("--- Starting Prometheus (AIRL) Policy Analysis ---")

# --- Model Parameters ---
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

# --- Model Paths ---
# This path points to the agent from the technically successful (but catastrophically performing) run
PROMETHEUS_AGENT_PATH = 'artifacts/models_act2_airl/generator_airl_episode_20000.pth'
MOVIE_EMBEDDINGS_PATH = 'artifacts/movie_embeddings.pkl'
MOVIE_DATA_PATH = 'data/raw/movie.csv'

device = torch.device("cpu") # Analysis can run on the CPU

# --- 2. LOAD MODELS AND DATA ---
print(f"Loading trained Prometheus agent from {PROMETHEUS_AGENT_PATH}...")

# Load the agent (Generator)
prometheus_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
prometheus_agent.load_state_dict(torch.load(PROMETHEUS_AGENT_PATH, map_location=device))
prometheus_agent.eval()

# Load embeddings and movie titles for analysis
movie_embeddings = joblib.load(MOVIE_EMBEDDINGS_PATH)
movies_df = pd.read_csv(MOVIE_DATA_PATH)
movie_id_to_title = pd.Series(movies_df.title.values, index=movies_df.movieId).to_dict()

print("Models and data loaded successfully.\n")


# --- 3. ANALYSIS FUNCTION ---
def analyze_policy_for_user(user_state, user_type):
    """Generates and prints a slate for a given hypothetical user state."""
    print(f"--- Analyzing Policy for: {user_type} ---")

    # We need a dummy env object for the state_to_vector function
    class DummyEnv:
        embedding_dim = EMBEDDING_DIM
        max_steps = 20
        # Attach the loaded embeddings for the state_to_vector function
        movie_embeddings = movie_embeddings

    dummy_env = DummyEnv()
    state_vec = state_to_vector(user_state, dummy_env)

    # Generate real candidates for this user
    user_history_ids = user_state.recent_history_ids
    prec_candidates = get_precision_recommendations(user_state.user_id, n=NUM_CANDIDATES_PER_TOOL)
    disc_candidates = get_discovery_recommendations(user_history_ids, n=NUM_CANDIDATES_PER_TOOL)

    candidate_pool_ids = prec_candidates + disc_candidates
    if len(candidate_pool_ids) < NUM_CANDIDATES:
        candidate_pool_ids.extend(prec_candidates[:NUM_CANDIDATES - len(candidate_pool_ids)])

    candidate_embs = torch.FloatTensor(
        [movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM)) for mid in candidate_pool_ids]
    ).unsqueeze(0).to(device)

    # Get the agent's chosen slate
    with torch.no_grad():
        action_indices, _ = prometheus_agent.choose_actions(
            torch.FloatTensor(state_vec).unsqueeze(0).to(device), candidate_embs
        )

    # Decode the slate
    chosen_movie_ids = [candidate_pool_ids[idx] for idx in action_indices[0]]

    # Print the results
    print(f"Generated Slate ({len(chosen_movie_ids)} items):")
    for i, movie_id in enumerate(chosen_movie_ids):
        item_type = "Precision" if movie_id in prec_candidates else "Discovery"
        title = movie_id_to_title.get(movie_id, "Unknown Title")
        print(f"  {i+1}. ({item_type}) ID: {movie_id:<6} - {title}")
    print("-" * 70 + "\n")


# --- 4. RUN ANALYSIS FOR DIFFERENT USER TYPES ---
if __name__ == "__main__":

    # Scenario 1: A brand new user
    new_user = UserState(user_id=1) # User ID 1 is a valid user in our dataset
    new_user.rating_count = 3
    new_user.avg_rating = 4.5
    new_user.recent_history_ids = [296, 593] # Pulp Fiction, Silence of the Lambs
    analyze_policy_for_user(new_user, "New User (3 ratings)")

    # Scenario 2: An established user with more history
    established_user = UserState(user_id=500) # User ID 500 is another valid user
    established_user.rating_count = 75
    established_user.avg_rating = 3.8
    established_user.recent_history_ids = [480, 589, 2571, 1210, 1196] # Jurassic Park, Terminator 2, The Matrix, Star Wars IV, Star Wars V
    analyze_policy_for_user(established_user, "Established User (75 ratings)")