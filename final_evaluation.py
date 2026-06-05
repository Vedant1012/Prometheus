# project_prometheus/final_evaluation.py

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
import os
import joblib

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment
from src.imitation_learning.generator import SlateGenerator
from src.agents.composition_agent import QNetwork as CompositionQNetwork
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. SETUP & CONFIGURATION ---
NUM_EVAL_EPISODES = 1000
NUM_SEEDS = 5

# --- Model Parameters ---
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

# --- Model Paths ---
PROMETHEUS_AGENT_PATH = 'artifacts/models_act2_airl/generator_airl_episode_20000.pth'
COMPOSITION_AGENT_PATH = 'artifacts/models_act1_optimized/composition_agent_episode_10000.pth'
BINARY_DQN_PATH = 'artifacts/binary_dqn_model.pth' # Path to the Project Alpha model
MOVIE_EMBEDDINGS_PATH = 'artifacts/movie_embeddings.pkl'

# --- The QNetwork class from Project Alpha (fixed output size of 2) ---
class BinaryQNetwork(torch.nn.Module):
    def __init__(self, state_size):
        super(BinaryQNetwork, self).__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(state_size, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 2)
        )
    def forward(self, state):
        return self.network(state)

# --- 2. EVALUATION LOOP ---
def run_evaluation(policy_name, env, num_episodes, device, models):
    """Runs a given policy and returns the list of total rewards."""
    total_rewards = []
    
    prometheus_agent = models['prometheus']
    composition_agent = models['composition']
    binary_dqn_agent = models['binary_dqn']
    movie_embeddings = models['embeddings']

    for _ in tqdm(range(num_episodes), desc=f"Evaluating {policy_name}"):
        state_obj = env.reset()
        episode_reward = 0.0
        done = False
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()

        while not done:
            state_vec = state_to_vector(state_obj, env)
            action_slate = []

            if policy_name == 'Kronos (AIRL)': # <-- CRITICAL FIX HERE
                with torch.no_grad():
                    prec_candidates = get_precision_recommendations(state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL)
                    disc_candidates = get_discovery_recommendations(user_history_ids, n=NUM_CANDIDATES_PER_TOOL)
                    candidate_pool_ids = prec_candidates + disc_candidates
                    if len(candidate_pool_ids) < NUM_CANDIDATES:
                        candidate_pool_ids.extend(prec_candidates[:NUM_CANDIDATES - len(candidate_pool_ids)])
                    candidate_embs = torch.FloatTensor(
                        [movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM)) for mid in candidate_pool_ids]
                    ).unsqueeze(0).to(device)
                    action_indices, _ = prometheus_agent.choose_actions(
                        torch.FloatTensor(state_vec).unsqueeze(0).to(device), candidate_embs
                    )
                    action_slate = [candidate_pool_ids[idx] for idx in action_indices[0]]

            elif policy_name == 'Composition Agent':
                with torch.no_grad():
                    q_values = composition_agent(torch.FloatTensor(state_vec).unsqueeze(0).to(device))
                    num_discovery_items = torch.argmax(q_values).item()
                    num_precision_items = 10 - num_discovery_items
                prec_recs = get_precision_recommendations(state_obj.user_id, n=num_precision_items)
                disc_recs = get_discovery_recommendations(user_history_ids, n=num_discovery_items)
                action_slate = prec_recs + disc_recs

            elif policy_name == 'Binary DQN (Alpha)':
                with torch.no_grad():
                    q_values = binary_dqn_agent(torch.FloatTensor(state_vec).unsqueeze(0).to(device))
                    action = torch.argmax(q_values).item() # 0 for precision, 1 for discovery
                if action == 0:
                    action_slate = get_precision_recommendations(state_obj.user_id, n=10)
                else:
                    action_slate = get_discovery_recommendations(user_history_ids, n=10)

            elif policy_name == 'Heuristic':
                action = 1 if state_obj.rating_count < 5 else 0
                if action == 0:
                    action_slate = get_precision_recommendations(state_obj.user_id, n=10)
                else:
                    action_slate = get_discovery_recommendations(user_history_ids, n=10)

            if len(action_slate) < 10:
                padding_needed = 10 - len(action_slate)
                padding_recs = get_precision_recommendations(state_obj.user_id, n=10 + padding_needed)
                action_slate.extend([rec for rec in padding_recs if rec not in action_slate][:padding_needed])

            next_state_obj, reward, done = env.step(action_slate[:10])
            state_obj = next_state_obj
            episode_reward += reward

        total_rewards.append(episode_reward)
    return total_rewards

# --- 3. MAIN SCRIPT ---
if __name__ == "__main__":
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    print("Loading all agent models...")
    models = {
        'prometheus': SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device),
        'composition': CompositionQNetwork(STATE_SIZE, 11).to(device),
        'binary_dqn': BinaryQNetwork(STATE_SIZE).to(device),
        'embeddings': joblib.load(MOVIE_EMBEDDINGS_PATH)
    }
    models['prometheus'].load_state_dict(torch.load(PROMETHEUS_AGENT_PATH, map_location=device))
    models['composition'].load_state_dict(torch.load(COMPOSITION_AGENT_PATH, map_location=device))
    models['binary_dqn'].load_state_dict(torch.load(BINARY_DQN_PATH, map_location=device))
    
    models['prometheus'].eval()
    models['composition'].eval()
    models['binary_dqn'].eval()
    print("Models loaded successfully.")

    all_results = {}
    policies_to_test = ['Kronos (AIRL)', 'Composition Agent', 'Binary DQN (Alpha)', 'Heuristic']

    for seed in range(1, NUM_SEEDS + 1):
        print(f"\n--- RUNNING UNIFIED EVALUATION FOR SEED {seed}/{NUM_SEEDS} ---")
        env = SlateRecSimEnvironment(seed=seed)
        for policy in policies_to_test:
            rewards = run_evaluation(policy, env, NUM_EVAL_EPISODES, device, models)
            if policy not in all_results:
                all_results[policy] = []
            all_results[policy].extend(rewards)

    # --- 4. REPORT RESULTS ---
    print("\n--- FINAL UNIFIED EVALUATION RESULTS ---")
    print("-" * 60)
    print(f"{'Policy':<25} | {'Mean Reward':<20} | {'Std. Error':<15}")
    print("-" * 60)
    sorted_policies = sorted(all_results.keys(), key=lambda p: np.mean(all_results[p]), reverse=True)
    for policy in sorted_policies:
        rewards = all_results[policy]
        mean_reward = np.mean(rewards)
        std_err = stats.sem(rewards)
        print(f"{policy:<25} | {mean_reward:<20.4f} | {std_err:<15.4f}")
    print("-" * 60)

    # --- 5. STATISTICAL VALIDATION ---
    print("\n--- STATISTICAL VALIDATION (T-TESTS, alpha=0.05) ---")
    
    heuristic_rewards = all_results['Heuristic']
    composition_rewards = all_results['Composition Agent']
    binary_rewards = all_results['Binary DQN (Alpha)']
    kronos_rewards = all_results['Kronos (AIRL)']

    # 1. Composition vs. Binary DQN (Proving methodological improvement)
    t_stat, p_value = stats.ttest_ind(composition_rewards, binary_rewards, equal_var=False)
    print(f"\n1. Composition Agent vs. Binary DQN (Alpha):")
    print(f"  > P-value: {p_value:.4f}")
    if p_value < 0.05 and np.mean(composition_rewards) > np.mean(binary_rewards):
        print("  > ✅ SIGNIFICANT: Composition Agent is superior.")
    else:
        print("  > ❌ NOT SIGNIFICANT.")

    # 2. Composition vs. Heuristic (Proving the "performance ceiling")
    t_stat, p_value = stats.ttest_ind(composition_rewards, heuristic_rewards, equal_var=False)
    print(f"\n2. Composition Agent vs. Heuristic:")
    print(f"  > P-value: {p_value:.4f}")
    if p_value >= 0.05:
        print("  > ❌ NOT SIGNIFICANT (a statistical tie).")
    elif np.mean(composition_rewards) > np.mean(heuristic_rewards):
        print("  > ✅ SIGNIFICANT: Composition Agent is superior.")
    else:
        print("  > ✅ SIGNIFICANT: Composition Agent is inferior.")

    # 3. Kronos vs. Heuristic (Proving the catastrophic failure)
    t_stat, p_value = stats.ttest_ind(kronos_rewards, heuristic_rewards, equal_var=False)
    print(f"\n3. Kronos (AIRL) vs. Heuristic:")
    print(f"  > P-value: {p_value:.4f}")
    if p_value < 0.05 and np.mean(kronos_rewards) < np.mean(heuristic_rewards):
        print("  > ✅ SIGNIFICANT: Kronos Agent is inferior.")
    else:
        print("  > ❌ NOT SIGNIFICANT.")

    print("-" * 60)