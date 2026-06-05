# project_prometheus/evaluate_act1.py

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
import os

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment
from src.agents.composition_agent import QNetwork as CompositionQNetwork
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. SETUP & CONFIGURATION ---
NUM_EVAL_EPISODES = 1000
NUM_SEEDS = 5 # Use multiple seeds for robust results

# --- Model Paths ---
# COMPOSITION_AGENT_PATH = 'artifacts/models_act1/composition_agent_episode_10000.pth'
COMPOSITION_AGENT_PATH = 'artifacts/models_act1_optimized/composition_agent_episode_10000.pth'
BINARY_DQN_PATH = 'artifacts/binary_dqn_model.pth' # The model from Project Alpha

# The QNetwork class from Project Alpha had a fixed output size of 2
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
def run_evaluation(policy_name, env, num_episodes):
    """Runs a given policy and returns the list of total rewards."""
    total_rewards = []
    
    # --- Load models inside the loop for multi-seed compatibility ---
    device = torch.device("cpu")
    STATE_SIZE = 389
    
    composition_network = CompositionQNetwork(STATE_SIZE, 11).to(device)
    composition_network.load_state_dict(torch.load(COMPOSITION_AGENT_PATH, map_location=device))
    composition_network.eval()

    binary_network = BinaryQNetwork(STATE_SIZE).to(device)
    binary_network.load_state_dict(torch.load(BINARY_DQN_PATH, map_location=device))
    binary_network.eval()
    
    for _ in tqdm(range(num_episodes), desc=f"Evaluating {policy_name}"):
        state_obj = env.reset()
        episode_reward = 0.0
        done = False
        
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()

        while not done:
            state_vec = state_to_vector(state_obj, env)
            action_slate = []

            if policy_name == 'Composition Agent':
                with torch.no_grad():
                    q_values = composition_network(torch.FloatTensor(state_vec).unsqueeze(0).to(device))
                    num_discovery_items = torch.argmax(q_values).item()
                num_precision_items = 10 - num_discovery_items
                
                prec_recs = get_precision_recommendations(state_obj.user_id, n=num_precision_items)
                disc_recs = get_discovery_recommendations(user_history_ids, n=num_discovery_items)
                action_slate = prec_recs + disc_recs

            elif policy_name == 'Binary DQN (Alpha)':
                with torch.no_grad():
                    q_values = binary_network(torch.FloatTensor(state_vec).unsqueeze(0).to(device))
                    action = torch.argmax(q_values).item()
                action_slate = get_precision_recommendations(state_obj.user_id, n=10) if action == 0 else get_discovery_recommendations(user_history_ids, n=10)

            elif policy_name == 'Heuristic':
                action = 1 if state_obj.rating_count < 5 else 0
                action_slate = get_precision_recommendations(state_obj.user_id, n=10) if action == 0 else get_discovery_recommendations(user_history_ids, n=10)

            # Pad slate if it's too short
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
    
    all_results = {}
    policies_to_test = ['Composition Agent', 'Binary DQN (Alpha)', 'Heuristic']
    
    for seed in range(1, NUM_SEEDS + 1):
        print(f"\n--- RUNNING EVALUATION FOR SEED {seed}/{NUM_SEEDS} ---")
        # Initialize environment with a new seed for each run
        env = SlateRecSimEnvironment(seed=seed) 
        
        for policy in policies_to_test:
            rewards = run_evaluation(policy, env, NUM_EVAL_EPISODES)
            if policy not in all_results:
                all_results[policy] = []
            all_results[policy].extend(rewards)

    # --- 4. REPORT RESULTS ---
    print("\n--- FINAL EVALUATION RESULTS (Act 1) ---")
    print("-" * 60)
    print(f"{'Policy':<25} | {'Mean Reward':<20} | {'Std. Error':<15}")
    print("-" * 60)
    
    results_summary = {}
    for policy, rewards in all_results.items():
        mean_reward = np.mean(rewards)
        std_err = stats.sem(rewards)
        results_summary[policy] = mean_reward
        print(f"{policy:<25} | {mean_reward:<20.4f} | {std_err:<15.4f}")
    
    print("-" * 60)

    # --- 5. STATISTICAL VALIDATION ---
    print("\n--- STATISTICAL VALIDATION (T-TEST) ---")
    
    # Compare Composition Agent vs. Heuristic
    t_stat_h, p_value_h = stats.ttest_ind(all_results['Composition Agent'], all_results['Heuristic'], equal_var=False)
    print(f"\nComposition Agent vs. Heuristic:")
    print(f"  > P-value: {p_value_h:.4f}")
    if p_value_h < 0.05 and results_summary['Composition Agent'] > results_summary['Heuristic']:
        print("  > ✅ Result is STATISTICALLY SIGNIFICANT. The Composition Agent is superior.")
    else:
        print("  > ❌ Result is NOT statistically significant.")

    # Compare Composition Agent vs. Binary DQN (Alpha)
    t_stat_d, p_value_d = stats.ttest_ind(all_results['Composition Agent'], all_results['Binary DQN (Alpha)'], equal_var=False)
    print(f"\nComposition Agent vs. Binary DQN (Alpha):")
    print(f"  > P-value: {p_value_d:.4f}")
    if p_value_d < 0.05 and results_summary['Composition Agent'] > results_summary['Binary DQN (Alpha)']:
        print("  > ✅ Result is STATISTICALLY SIGNIFICANT. The Composition Agent is superior.")
    else:
        print("  > ❌ Result is NOT statistically significant.")
        
    print("-" * 60)