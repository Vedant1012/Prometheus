# project_prometheus/probe_reward_function.py (Final Corrected Version)

import torch
import numpy as np
import os
import joblib

# --- Import our custom modules ---
from src.environments.slate_env import UserState
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from train_composition_agent import state_to_vector

# --- 1. SETUP & CONFIGURATION ---
print("--- Starting Kronos Reward Function Probe ---")

# --- Model & Data Paths ---
# Using the 7000-episode checkpoint as it's the last one from our failed run
DISCRIMINATOR_PATH = 'artifacts/models_act3_kronos/discriminator_kronos_episode_7000.pth'
MOVIE_EMBEDDINGS_PATH = 'artifacts/movie_embeddings.pkl'

# --- Model Parameters (must match training) ---
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
GAMMA = 0.99

# --- Test Case Configuration ---
TEST_USER_ID = 500 # An established user
TEST_ACTION_MOVIE_ID = 2571 # The movie 'The Matrix (1999)'

device = torch.device("cpu")

# --- 2. LOAD THE TRAINED DISCRIMINATOR AND EMBEDDINGS ---
print(f"Loading trained Kronos discriminator from {DISCRIMINATOR_PATH}...")
discriminator = AIRLDiscriminator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, gamma=GAMMA).to(device)
discriminator.load_state_dict(torch.load(DISCRIMINATOR_PATH, map_location=device))
discriminator.eval()
movie_embeddings = joblib.load(MOVIE_EMBEDDINGS_PATH)
print("Model and data loaded successfully.\n")

# --- 3. CONSTRUCT THE TEST CASE ---

# --- State Vector (s) ---
class DummyEnv:
    embedding_dim = EMBEDDING_DIM
    max_steps = 20
    movie_embeddings = movie_embeddings

established_user = UserState(user_id=TEST_USER_ID)
established_user.rating_count = 75
established_user.avg_rating = 3.8
established_user.recent_history_ids = [480, 589, 2571, 1210, 1196]
state_vec = torch.FloatTensor(state_to_vector(established_user, DummyEnv())).to(device)

# --- Action Embedding (a) ---
action_emb = torch.FloatTensor(movie_embeddings[TEST_ACTION_MOVIE_ID]).to(device)

# --- Context Vectors (c) ---
context_empty = torch.zeros(EMBEDDING_DIM).to(device)
context_with_matrix = torch.FloatTensor(movie_embeddings[TEST_ACTION_MOVIE_ID]).to(device)

# --- 4. PROBE THE REWARD FUNCTION & REPORT RESULTS ---
print("--- Probing the learned reward function g(s, a, c) ---")
print(f"User State (s): Established user (ID {TEST_USER_ID})")
print(f"Action (a): Recommend movie ID {TEST_ACTION_MOVIE_ID} ('The Matrix')")
print("-" * 60)

with torch.no_grad():
    # --- CORRECTED: Capture the second return value (generator_reward) ---
    _, reward_val_empty = discriminator.forward(state_vec.unsqueeze(0), action_emb.unsqueeze(0), context_empty.unsqueeze(0))
    reward_empty = reward_val_empty.item()
    print(f"Reward given empty context (c = empty):   {reward_empty:.4f}")
    
    _, reward_val_matrix = discriminator.forward(state_vec.unsqueeze(0), action_emb.unsqueeze(0), context_with_matrix.unsqueeze(0))
    reward_matrix = reward_val_matrix.item()
    print(f"Reward given context with 'Matrix' (c = a): {reward_matrix:.4f}")
    # --- END CORRECTION ---

print("-" * 60)

# --- 5. ANALYZE THE RESULT ---
print("\n--- Forensic Analysis ---")
if reward_matrix < (reward_empty * 0.9):
    change_pct = ((reward_matrix - reward_empty) / abs(reward_empty)) * 100
    print(f"✅ SUCCESS: The reward decreased by {change_pct:.2f}%.")
    print("This indicates the context-aware mechanism learned to penalize repetition.")
else:
    print("❌ FAILURE: The reward did not significantly decrease.")
    print("This is the 'smoking gun': it proves the context-aware mechanism failed to learn a penalty for repetition.")
    print("The agent had no incentive to build a diverse slate.")