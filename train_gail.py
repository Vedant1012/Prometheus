# project_prometheus/train_gail.py (Corrected and Final Version)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# --- Import our custom modules ---
from src.environments.slate_env import SlateRecSimEnvironment
from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.discriminator import SlateDiscriminator
from src.utils.candidate_generators import get_precision_recommendations, get_discovery_recommendations
from train_composition_agent import state_to_vector

# --- 1. CONFIGURATION ---
NUM_EPISODES = 20000
# GEN_LEARNING_RATE = 3e-5
# DISC_LEARNING_RATE = 3e-5
# Make the Generator learn 10x faster than the Discriminator
GEN_LEARNING_RATE = 1e-4
DISC_LEARNING_RATE = 1e-5
BATCH_SIZE = 64
NUM_CANDIDATES_PER_TOOL = 20
NUM_CANDIDATES = NUM_CANDIDATES_PER_TOOL * 2

STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
SLATE_SIZE = 10

MODEL_SAVE_DIR = 'artifacts/models_act2'
EXPERT_SLATES_PATH = 'artifacts/expert_slates.csv'
RESULTS_CSV_PATH = 'results/training_results_act2.csv'
SAVE_EVERY = 1000

# --- 2. DATA LOADING ---
def load_expert_data(device):
    # (This function remains the same)
    print(f"Loading expert slates from {EXPERT_SLATES_PATH}...")
    slates_df = pd.read_csv(EXPERT_SLATES_PATH)
    expert_slates = slates_df['slate'].apply(lambda x: [int(i) for i in x.split(' ')]).tolist()
    expert_slates_tensor = torch.LongTensor(expert_slates).to(device)
    dataset = TensorDataset(expert_slates_tensor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"Loaded {len(expert_slates)} expert slates.")
    return dataloader

# --- 3. MAIN TRAINING SCRIPT ---
if __name__ == "__main__":
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    env = SlateRecSimEnvironment()
    expert_dataloader = load_expert_data(device)
    
    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(device)
    # --- NEW LINE: Load the pre-trained weights ---
    generator.load_state_dict(torch.load('artifacts/models_act2/generator_pretrained.pth'))
    # --- END NEW LINE ---
    discriminator = SlateDiscriminator(EMBEDDING_DIM, SLATE_SIZE, HIDDEN_DIM).to(device)
    
    gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LEARNING_RATE)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=DISC_LEARNING_RATE)
    
    disc_criterion = torch.nn.BCELoss()

    print("Starting the adversarial training process for the Prometheus Agent (Act 2)...")
    
    for episode in tqdm(range(1, NUM_EPISODES + 1), desc="GAIL Training"):
        
        # --- PHASE 1: TRAIN THE DISCRIMINATOR ---
        real_slates = next(iter(expert_dataloader))[0]
        
        # --- MODIFIED LOGIC: Generate fakes with real candidates ---
        state_obj = env.reset()
        user_state_vec = torch.FloatTensor(state_to_vector(state_obj, env)).unsqueeze(0).to(device)
        user_history_ids = env.train_df[env.train_df['userId'] == state_obj.user_id]['movieId'].tolist()
        
        prec_candidates = get_precision_recommendations(state_obj.user_id, n=NUM_CANDIDATES_PER_TOOL)
        disc_candidates = get_discovery_recommendations(user_history_ids, n=NUM_CANDIDATES_PER_TOOL)
        
        candidate_pool_ids = prec_candidates + disc_candidates
        # Pad if we don't have enough candidates
        if len(candidate_pool_ids) < NUM_CANDIDATES:
            candidate_pool_ids.extend(prec_candidates[:NUM_CANDIDATES - len(candidate_pool_ids)])

        candidate_embs = torch.FloatTensor(
            [discriminator.movie_embeddings.get(mid, np.zeros(EMBEDDING_DIM)) for mid in candidate_pool_ids]
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            action_indices, _ = generator.choose_actions(user_state_vec.expand(BATCH_SIZE, -1), candidate_embs.expand(BATCH_SIZE, -1, -1))
        
        # Map action indices back to actual movie IDs for the fake slate
        fake_slates_list = [[candidate_pool_ids[idx] for idx in batch] for batch in action_indices]
        fake_slates = torch.LongTensor(fake_slates_list).to(device)
        # --- END MODIFIED LOGIC ---

        disc_optimizer.zero_grad()
        loss_real = disc_criterion(discriminator(real_slates), torch.ones(BATCH_SIZE, 1, device=device))
        loss_fake = disc_criterion(discriminator(fake_slates), torch.zeros(BATCH_SIZE, 1, device=device))
        disc_loss = loss_real + loss_fake
        disc_loss.backward()
        disc_optimizer.step()

        # --- PHASE 2: TRAIN THE GENERATOR (OUR AGENT) ---
        gen_optimizer.zero_grad()
        
        # The Generator's reward comes from fooling the discriminator
        rewards = discriminator(fake_slates) # Use the same fake slates from above
        
        # To get the log_probs, we need to re-run the choose_actions for the same user state
        # (This is standard in policy gradient methods when state is complex)
        _, log_probs = generator.choose_actions(user_state_vec, candidate_embs)
        
        gen_loss = -torch.mean(log_probs * rewards)
        gen_loss.backward()
        gen_optimizer.step()
        
        if episode % SAVE_EVERY == 0:
            print(f"\nEpisode {episode}: Gen Loss: {gen_loss.item():.4f}, Disc Loss: {disc_loss.item():.4f}")
            torch.save(generator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'generator_episode_{episode}.pth'))
            torch.save(discriminator.state_dict(), os.path.join(MODEL_SAVE_DIR, f'discriminator_episode_{episode}.pth'))

    print("\nAdversarial training finished.")