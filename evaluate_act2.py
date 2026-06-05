# project_prometheus/evaluate_act2.py

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
import os

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment
from src.imitation_learning.generator import SlateGenerator
from src.agents.composition_agent import QNetwork as CompositionQNetwork
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. SETUP & CONFIGURATION ---
NUM_EVAL_EPISODES = 1000
NUM_SEEDS = 5 # Use multiple seeds for robust results

# --- Model Parameters ---
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

# --- Model Paths ---
PROMETHEUS_AGENT_PATH = 'artifacts/models_act2_airl/generator_airl_episode_20000.pth'
COMPOSITION_AGENT_PATH = 'artifacts/models_act1_optimized/composition_agent_episode_10000.pth'
MOVIE_EMBEDDINGS_PATH = 'artifacts/movie_embeddings.pkl'

# --- 2. EVALUATION LOOP ---
def run_evaluation(policy_name, env, num_episodes, device):
    """Runs a given policy and returns the list of total rewards."""
    total_rewards = []

    # --- Load models inside the loop for multi-seed compatibility ---
    # Load Prometheus (AIRL) Agent
    prometheus_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    prometheus_agent.load_state_dict(torch.load(PROMETHEUS_AGENT_PATH, map_location=device))
    prometheus_agent.eval()

    # Load Composition Agent
    composition_agent = CompositionQNetwork(STATE_SIZE, 11).to(device)
    composition_agent.load_state_dict(torch.load(COMPOSITION_AGENT_PATH, map_location=device))
    composition_agent.eval()
    
    # Load movie embeddings for Prometheus Agent
    import joblib
    movie_embeddings = joblib.load(MOVIE_EMBEDDINGS_PATH)

    for _ in tqdm(range(num_episodes), desc=f"Evaluating {policy_name}"):
        state_obj = env.reset()
        episode_reward = 0.0
        done = False
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()

        while not done:
            state_vec = state_to_vector(state_obj, env)
            action_slate = []

            if policy_name == 'Prometheus (AIRL)':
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

            elif policy_name == 'Heuristic':
                action = 1 if state_obj.rating_count < 5 else 0
                if action == 0:
                    action_slate = get_precision_recommendations(state_obj.user_id, n=10)
                else:
                    action_slate = get_discovery_recommendations(user_history_ids, n=10)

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
    device = torch.device("cpu") # Evaluation can run on CPU for wider compatibility
    print(f"Using device: {device}")

    all_results = {}
    policies_to_test = ['Prometheus (AIRL)', 'Composition Agent', 'Heuristic']

    for seed in range(1, NUM_SEEDS + 1):
        print(f"\n--- RUNNING EVALUATION FOR SEED {seed}/{NUM_SEEDS} ---")
        env = SlateRecSimEnvironment(seed=seed)

        for policy in policies_to_test:
            rewards = run_evaluation(policy, env, NUM_EVAL_EPISODES, device)
            if policy not in all_results:
                all_results[policy] = []
            all_results[policy].extend(rewards)

    # --- 4. REPORT RESULTS ---
    print("\n--- FINAL EVALUATION RESULTS (Act 2) ---")
    print("-" * 60)
    print(f"{'Policy':<25} | {'Mean Reward':<20} | {'Std. Error':<15}")
    print("-" * 60)

    results_summary = {}
    # Sort results by mean reward for the final table
    sorted_policies = sorted(all_results.keys(), key=lambda p: np.mean(all_results[p]), reverse=True)

    for policy in sorted_policies:
        rewards = all_results[policy]
        mean_reward = np.mean(rewards)
        std_err = stats.sem(rewards)
        results_summary[policy] = mean_reward
        print(f"{policy:<25} | {mean_reward:<20.4f} | {std_err:<15.4f}")

    print("-" * 60)

    # --- 5. STATISTICAL VALIDATION ---
    print("\n--- STATISTICAL VALIDATION (T-TEST) ---")

    # Compare Prometheus vs. Heuristic
    prometheus_rewards = all_results['Prometheus (AIRL)']
    heuristic_rewards = all_results['Heuristic']
    
    t_stat_h, p_value_h = stats.ttest_ind(prometheus_rewards, heuristic_rewards, equal_var=False)
    print(f"\nPrometheus (AIRL) vs. Heuristic:")
    print(f"  > P-value: {p_value_h:.4f}")
    if p_value_h < 0.05 and results_summary['Prometheus (AIRL)'] > results_summary['Heuristic']:
        print("  > ✅ Result is STATISTICALLY SIGNIFICANT. The Prometheus Agent is superior.")
    else:
        print("  > ❌ Result is NOT statistically significant.")

    print("-" * 60)