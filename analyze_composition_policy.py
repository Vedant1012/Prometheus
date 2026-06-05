# project_prometheus/analyze_composition_policy.py

import torch
import numpy as np
import os

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.agents.composition_agent import QNetwork # We only need the QNetwork for analysis
from train_composition_agent import state_to_vector # Reuse our state conversion function

# --- 1. SETUP ---
print("--- Starting Composition Policy Analysis ---")

# --- Path to our final trained model from Act 1 ---
# MODEL_PATH = 'artifacts/models_act1/composition_agent_episode_10000.pth'
MODEL_PATH = 'artifacts/models_act1_optimized/composition_agent_episode_10000.pth'
STATE_SIZE = 389
ACTION_SIZE = 11

device = torch.device("cpu") # Analysis can run on the CPU

# --- 2. LOAD THE TRAINED AGENT'S BRAIN ---
print(f"Loading trained model from {MODEL_PATH}...")

# Initialize a new QNetwork with the same architecture
policy_network = QNetwork(STATE_SIZE, ACTION_SIZE)

# Load the saved weights from our training run
policy_network.load_state_dict(torch.load(MODEL_PATH, map_location=device))

# Set the network to evaluation mode (this disables things like dropout)
policy_network.eval()
print("Model loaded successfully.")

# We need to initialize an environment object to get access to its properties
# for the state_to_vector function.
env = SlateRecSimEnvironment()

# --- 3. PROBE THE AGENT'S POLICY ---
def get_agent_action(state_obj, network):
    """A helper function to get the agent's preferred action for a given state."""
    state_vec = state_to_vector(state_obj, env)
    state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(device)
    
    with torch.no_grad():
        q_values = network(state_tensor)
        # The action is the index with the highest Q-value, which corresponds
        # to the number of discovery items.
        action_index = torch.argmax(q_values).item()
        return action_index

print("\n--- Analyzing Policy based on User's Rating Count ---")
print("This shows the slate composition the agent would choose for a user")
print("at different points in their journey.")
print("-" * 60)
print(f"{'Rating Count':<15} | {'Learned Action (Composition)':<30}")
print("-" * 60)

# We will test a range of rating counts
rating_counts_to_test = [1, 2, 3, 4, 5, 10, 15, 20, 30, 50, 75, 100]

for count in rating_counts_to_test:
    # Create a hypothetical user state
    hypothetical_user = UserState(user_id='hypothetical')
    hypothetical_user.rating_count = count
    # Assume average values for other features to isolate the effect of rating_count
    hypothetical_user.avg_rating = 3.8 
    hypothetical_user.genre_diversity = 1.5

    # Get the agent's decision for this hypothetical user
    num_discovery_items = get_agent_action(hypothetical_user, policy_network)
    num_precision_items = 10 - num_discovery_items

    # Format the output for clarity
    action_str = f"({num_precision_items} Precision, {num_discovery_items} Discovery)"
    print(f"{count:<15} | {action_str:<30}")

print("-" * 60)