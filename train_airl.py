# # project_prometheus/train_airl.py (Final, Corrected for Gradients)

# import torch
# import torch.optim as optim
# import torch.nn as nn
# from torch.utils.data import DataLoader, TensorDataset
# import pandas as pd
# import numpy as np
# import os
# from tqdm import tqdm

# # --- Import our custom modules ---
# from src.environments.slate_env import SlateRecSimEnvironment, UserState
# from src.imitation_learning.generator import SlateGenerator
# from src.imitation_learning.airl_discriminator import AIRLDiscriminator
# from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
# from train_composition_agent import state_to_vector

# # --- 1. CONFIGURATION ---
# NUM_EPISODES = 20000
# GEN_LEARNING_RATE = 1e-4
# DISC_LEARNING_RATE = 1e-5
# BATCH_SIZE = 64
# NUM_CANDIDATES_PER_TOOL = 20
# NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2
# GAMMA = 0.99
# STATE_SIZE = 389
# EMBEDDING_DIM = 384
# HIDDEN_DIM = 256
# SLATE_SIZE = 10
# MODEL_SAVE_DIR = 'artifacts/models_act2_airl'
# EXPERT_SLATES_PATH = 'artifacts/expert_slates.csv'
# SAVE_EVERY = 1000

# # --- 2. DATA LOADING & COLLECTION ---
# def load_expert_transitions(env, device):
#     # (This function is correct and remains the same)
#     print("Processing expert histories to create (s, a) transitions...")
#     expert_df = pd.read_csv(EXPERT_SLATES_PATH)
#     expert_user_ids = expert_df['userId'].unique()
#     transitions = []
#     for user_id in tqdm(expert_user_ids, desc="Loading Expert Data"):
#         history = env.train_df[env.train_df['userId'] == user_id].sort_values(by='timestamp')
#         if len(history) < 2: continue
#         state_obj = UserState(user_id)
#         for i in range(1, len(history)):
#             current_row = history.iloc[i]
#             prev_history = history.iloc[:i]
#             state_obj.rating_count = len(prev_history)
#             state_obj.avg_rating = prev_history['rating'].mean()
#             state_obj.recent_history_ids = prev_history.tail(5)['movieId'].tolist()
#             state_vec = state_to_vector(state_obj, env)
#             action = current_row['movieId']
#             transitions.append((state_vec, action))
#     states, actions = zip(*transitions)
#     states_tensor = torch.FloatTensor(np.array(states)).to(device)
#     actions_tensor = torch.LongTensor(np.array(actions)).to(device)
#     dataset = TensorDataset(states_tensor, actions_tensor)
#     dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
#     print(f"Loaded {len(transitions)} expert state-action transitions.")
#     return dataloader

# def collect_policy_trajectories(env, generator, discriminator, batch_size, device):
#     """Efficiently collects a batch of trajectories from the policy."""
#     batch_states = []
#     batch_actions = []
#     batch_log_probs = []

#     for _ in range(batch_size):
#         state_obj = env.reset()
#         user_state_vec = state_to_vector(state_obj, env)
        
#         user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()
#         prec_candidates = get_precision_recommendations(state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL)
#         disc_candidates = get_discovery_recommendations(user_history_ids, n=NUM_CANDIDATES_PER_TOOL)
#         candidate_pool_ids = prec_candidates + disc_candidates
#         if len(candidate_pool_ids) < NUM_CANDIDATES:
#             candidate_pool_ids.extend(prec_candidates[:NUM_CANDIDATES - len(candidate_pool_ids)])

#         candidate_embs = torch.FloatTensor(
#             [discriminator.movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM)) for mid in candidate_pool_ids]
#         ).unsqueeze(0).to(device)

#         # --- MODIFIED: Removed the `with torch.no_grad():` block ---
#         action_indices, log_probs = generator.choose_actions(
#             torch.FloatTensor(user_state_vec).unsqueeze(0).to(device), candidate_embs
#         )
#         # --- END MODIFICATION ---
        
#         chosen_movie_ids = [candidate_pool_ids[idx] for idx in action_indices[0]]
        
#         states_for_traj = torch.FloatTensor(user_state_vec).unsqueeze(0).expand(SLATE_SIZE, -1)
        
#         batch_states.append(states_for_traj)
#         batch_actions.append(torch.LongTensor(chosen_movie_ids))
#         batch_log_probs.append(log_probs.squeeze(0))

#     return (
#         torch.cat(batch_states).to(device),
#         torch.cat(batch_actions).to(device),
#         torch.cat(batch_log_probs).to(device)
#     )

# # --- 3. MAIN TRAINING SCRIPT ---
# if __name__ == "__main__":
#     if not os.path.exists(MODEL_SAVE_DIR):
#         os.makedirs(MODEL_SAVE_DIR)
        
#     device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
#     print(f"Using device: {device}")

#     env = SlateRecSimEnvironment()
#     expert_dataloader = load_expert_transitions(env, device)
    
#     generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
#     try:
#         generator.load_state_dict(torch.load('artifacts/models_act2/generator_pretrained.pth', map_location=device))
#         print("Successfully loaded pre-trained generator weights.")
#     except FileNotFoundError:
#         print("Pre-trained generator not found. Starting from scratch.")

#     discriminator = AIRLDiscriminator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM).to(device)
    
#     gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)
#     disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
#     disc_criterion = nn.BCEWithLogitsLoss()

#     print("Starting the AIRL training process...")
    
#     for episode in tqdm(range(1, NUM_EPISODES + 1), desc="AIRL Training"):
        
#         policy_states, policy_actions, policy_log_probs = collect_policy_trajectories(
#             env, generator, discriminator, BATCH_SIZE, device
#         )
        
#         # --- PHASE 1: TRAIN THE DISCRIMINATOR ---
#         disc_optimizer.zero_grad()
        
#         expert_states, expert_actions = next(iter(expert_dataloader))
        
#         expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
#         r_expert, _ = discriminator(expert_states, expert_action_embs)
        
#         sample_indices = torch.randint(0, policy_states.shape[0], (BATCH_SIZE,))
        
#         # We need to detach policy tensors here so gradients don't flow from discriminator to generator
#         policy_action_embs = discriminator.get_action_embedding(policy_actions[sample_indices].detach(), device)
#         r_policy, _ = discriminator(policy_states[sample_indices].detach(), policy_action_embs)

#         disc_loss = disc_criterion(r_expert, torch.ones_like(r_expert)) + \
#                     disc_criterion(r_policy, torch.zeros_like(r_policy))
        
#         disc_loss.backward()
#         disc_optimizer.step()

#         # --- PHASE 2: TRAIN THE GENERATOR ---
#         gen_optimizer.zero_grad()
        
#         policy_states_flat = policy_states.view(-1, STATE_SIZE)
#         policy_actions_flat = policy_actions.view(-1)
#         policy_log_probs_flat = policy_log_probs.view(-1)

#         with torch.no_grad():
#             policy_action_embs_flat = discriminator.get_action_embedding(policy_actions_flat, device)
#             rewards, _ = discriminator(policy_states_flat, policy_action_embs_flat)
        
#         gen_loss = -torch.mean(policy_log_probs_flat * rewards.squeeze(-1))
#         gen_loss.backward()
#         gen_optimizer.step()
        
#         if episode % SAVE_EVERY == 0:
#             print(f"\nEpisode {episode}: Gen Loss: {gen_loss.item():.4f}, Disc Loss: {disc_loss.item():.4f}")
#             torch.save(generator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'generator_airl_episode_{episode}.pth'))
#             torch.save(discriminator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'discriminator_airl_episode_{episode}.pth'))

#     print("\nAIRL training finished.")


# Version 2

# project_prometheus/train_airl.py (Final "Kronos" Version)

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.airl_discriminator import AIRLDiscriminator
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. CONFIGURATION ---
NUM_EPISODES = 20000
GEN_LEARNING_RATE = 1e-4
DISC_LEARNING_RATE = 1e-5
BATCH_SIZE = 64
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
SLATE_SIZE = 10
MODEL_SAVE_DIR = 'artifacts/models_act3_kronos'
EXPERT_SLATES_PATH = 'artifacts/expert_slates.csv'
SAVE_EVERY = 1000

# --- 2. DATA LOADING ---
# --- NEW: Rewritten to generate context-aware transitions ---
def load_expert_transitions(env, discriminator, device):
    print("Processing expert slates to create (s, a, context) transitions...")
    slates_df = pd.read_csv(EXPERT_SLATES_PATH)
    expert_slates = slates_df['slate'].apply(lambda x: [int(i) for i in x.split(' ')]).tolist()

    transitions = []
    # Use a subset of slates for faster data processing
    for slate in tqdm(expert_slates[:20000], desc="Processing Expert Slates"):
        # We use a dummy state for this pre-processing step
        dummy_state_vec = np.zeros(STATE_SIZE, dtype=np.float32)
        context_embs = []

        for i in range(SLATE_SIZE - 1):
            # Context is built from items 0 to i-1
            if i > 0:
                context_embs.append(discriminator.movie_embeddings.get(slate[i-1], np.zeros(EMBEDDING_DIM)))
            
            if not context_embs:
                slate_context = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            else:
                slate_context = np.mean(context_embs, axis=0)

            action = slate[i]
            transitions.append((dummy_state_vec, action, slate_context))

    states, actions, contexts = zip(*transitions)
    states_tensor = torch.FloatTensor(np.array(states)).to(device)
    actions_tensor = torch.LongTensor(np.array(actions)).to(device)
    contexts_tensor = torch.FloatTensor(np.array(contexts)).to(device)

    dataset = TensorDataset(states_tensor, actions_tensor, contexts_tensor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"Loaded {len(transitions)} expert transitions.")
    return dataloader

# --- 3. MAIN TRAINING SCRIPT ---
if __name__ == "__main__":
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    env = SlateRecSimEnvironment()
    discriminator = AIRLDiscriminator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM).to(device)
    expert_dataloader = load_expert_transitions(env, discriminator, device)

    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    try:
        generator.load_state_dict(torch.load('artifacts/models_act2/generator_pretrained.pth', map_location=device))
        print("Successfully loaded pre-trained generator weights.")
    except FileNotFoundError:
        print("Pre-trained generator not found. Starting from scratch.")

    gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
    disc_criterion = nn.BCEWithLogitsLoss()

    print("Starting the Context-Aware AIRL ('Kronos') training process...")

    for episode in tqdm(range(1, NUM_EPISODES + 1), desc="Kronos AIRL Training"):
        
        # --- Collect a trajectory from the policy ---
        state_obj = env.reset()
        user_state_vec = state_to_vector(state_obj, env)
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()
        
        prec_candidates = get_precision_recommendations(state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL)
        disc_candidates = get_discovery_recommendations(user_history_ids, n=NUM_CANDIDATES_PER_TOOL)
        candidate_pool_ids = prec_candidates + disc_candidates
        if len(candidate_pool_ids) < NUM_CANDIDATES:
            candidate_pool_ids.extend(prec_candidates[:NUM_CANDIDATES - len(candidate_pool_ids)])

        candidate_embs = torch.FloatTensor(
            [discriminator.movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM)) for mid in candidate_pool_ids]
        ).unsqueeze(0).to(device)
        
        # Generator produces the full slate and associated log_probs
        action_indices, log_probs = generator.choose_actions(
            torch.FloatTensor(user_state_vec).unsqueeze(0).to(device), candidate_embs
        )
        
        # --- PHASE 1: TRAIN THE DISCRIMINATOR ---
        disc_optimizer.zero_grad()

        # Get a batch of expert data
        expert_states, expert_actions, expert_contexts = next(iter(expert_dataloader))
        expert_action_embs = discriminator.get_action_embedding(expert_actions, device)
        r_expert, _ = discriminator(expert_states, expert_action_embs, expert_contexts)

        # Use the collected policy trajectory as fake data
        policy_slates_contexts = []
        policy_actions = []
        context_embs_collector = []
        for i in range(SLATE_SIZE):
            if i > 0:
                # Get embedding for the previous action
                prev_action_idx = action_indices[0, i-1].item()
                prev_movie_id = candidate_pool_ids[prev_action_idx]
                context_embs_collector.append(discriminator.movie_embeddings.get(prev_movie_id, np.zeros(EMBEDDING_DIM)))
            
            if not context_embs_collector:
                current_context = torch.zeros(EMBEDDING_DIM).to(device)
            else:
                current_context = torch.mean(torch.FloatTensor(np.array(context_embs_collector)), dim=0).to(device)
            
            policy_slates_contexts.append(current_context)
            
            action_idx = action_indices[0, i].item()
            policy_actions.append(candidate_pool_ids[action_idx])

        policy_contexts_tensor = torch.stack(policy_slates_contexts)
        policy_actions_tensor = torch.LongTensor(policy_actions).to(device)
        policy_states_tensor = torch.FloatTensor(user_state_vec).expand(SLATE_SIZE, -1).to(device)
        
        policy_action_embs = discriminator.get_action_embedding(policy_actions_tensor, device)
        r_policy, _ = discriminator(policy_states_tensor, policy_action_embs, policy_contexts_tensor)
        
        # We need to sample from expert/policy data to have equal batch sizes for the loss
        r_expert_sampled = r_expert[:SLATE_SIZE]
        
        disc_loss = disc_criterion(r_expert_sampled, torch.ones_like(r_expert_sampled)) + \
                    disc_criterion(r_policy, torch.zeros_like(r_policy))

        disc_loss.backward(retain_graph=True) # Retain graph for generator update
        disc_optimizer.step()

        # --- PHASE 2: TRAIN THE GENERATOR ---
        gen_optimizer.zero_grad()

        # Calculate context-aware rewards for the trajectory
        rewards = []
        with torch.no_grad():
            for i in range(SLATE_SIZE):
                step_context = policy_contexts_tensor[i].unsqueeze(0)
                step_action_emb = policy_action_embs[i].unsqueeze(0)
                step_state = policy_states_tensor[i].unsqueeze(0)
                _, step_reward = discriminator(step_state, step_action_emb, step_context)
                rewards.append(step_reward)

        rewards = torch.cat(rewards).squeeze()
        
        # Policy gradient update
        gen_loss = -torch.mean(log_probs.squeeze() * rewards)
        gen_loss.backward()
        gen_optimizer.step()

        if episode % SAVE_EVERY == 0:
            print(f"\nEpisode {episode}: Gen Loss: {gen_loss.item():.4f}, Disc Loss: {disc_loss.item():.4f}")
            torch.save(generator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'generator_kronos_episode_{episode}.pth'))
            torch.save(discriminator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'discriminator_kronos_episode_{episode}.pth'))
            
    print("\n'Kronos' AIRL training finished.")