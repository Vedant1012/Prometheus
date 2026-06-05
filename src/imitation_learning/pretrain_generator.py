# src/imitation_learning/pretrain_generator.py
# (Original logic, with dynamic VOCAB_SIZE + universal device + 20 epochs + BC filename)

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# We need to add the project root to the path for command-line execution
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.imitation_learning.generator import SlateGenerator
from src.imitation_learning.discriminator import SlateDiscriminator

# --- 1. CONFIGURATION ---
NUM_EPOCHS = 20              # Sufficient for convergence
LEARNING_RATE = 3e-4
BATCH_SIZE = 256             # Good size for RTX 5060
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
SLATE_SIZE = 10
EXPERT_SLATES_PATH = 'artifacts/expert_slates.csv'
MODEL_SAVE_PATH = 'artifacts/models_act2/bc_baseline_agent.pth'  # Renamed for BC

# --- 2. CUSTOM DATASET AND COLLATE FUNCTION ---
class SlateImitationDataset(Dataset):
    def __init__(self, slates_tensor):
        self.examples = []
        for slate in slates_tensor:
            # create (context, target) pairs within each length-10 slate
            # Context: [Item1] -> Target: Item2
            # Context: [Item1, Item2] -> Target: Item3
            for i in range(1, SLATE_SIZE):
                context = slate[:i]
                target = slate[i]
                self.examples.append((context, target))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        context, target = self.examples[idx]
        return context, target

# Custom collate function to handle variable-length contexts
def collate_fn(batch):
    contexts, targets = zip(*batch)
    # Pad context sequences to the length of the longest sequence in the batch
    padded_contexts = pad_sequence(contexts, batch_first=True, padding_value=0)
    # Stack targets into a single tensor
    targets_tensor = torch.stack(targets, 0)
    return padded_contexts, targets_tensor

# --- 3. MAIN PRE-TRAINING SCRIPT ---
if __name__ == "__main__":
    # Universal device selection (CUDA -> MPS -> CPU)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    # Load expert slates
    slates_df = pd.read_csv(EXPERT_SLATES_PATH)
    expert_slates = slates_df['slate'].apply(lambda x: [int(i) for i in x.split(' ')]).tolist()

    # --- DYNAMIC VOCAB FIX (Prevents CUDA Assertion Error) ---
    all_ids = [mid for slate in expert_slates for mid in slate]
    max_id = max(all_ids)
    VOCAB_SIZE = max_id + 1
    print(f"Max movieId in expert slates: {max_id}, using VOCAB_SIZE={VOCAB_SIZE}")

    expert_slates_tensor = torch.LongTensor(expert_slates)
    dataset = SlateImitationDataset(expert_slates_tensor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    print(f"Created imitation dataset with {len(dataset)} examples.")

    # Generator: full vocab during BC
    generator = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, VOCAB_SIZE).to(device)

    # Discriminator: only used to load SBERT movie embeddings
    discriminator = SlateDiscriminator(EMBEDDING_DIM, SLATE_SIZE, HIDDEN_DIM).to(device)
    movie_id_embeddings = {
        k: torch.FloatTensor(v).to(device)
        for k, v in discriminator.movie_embeddings.items()
    }

    optimizer = optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("Starting Generator pre-training (Behavioral Cloning)...")

    # Dummy user state (BC just teaches the LSTM dynamics, state is less critical here)
    dummy_user_state = torch.zeros(1, STATE_SIZE).to(device)

    for epoch in range(1, NUM_EPOCHS + 1):
        total_loss = 0.0
        
        for context_ids_batch, target_ids_batch in tqdm(dataloader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"):
            optimizer.zero_grad()
            context_ids_batch = context_ids_batch.to(device)   # (batch, seq_len)
            target_ids_batch = target_ids_batch.to(device)     # (batch,)

            # Initialize hidden state for the entire batch
            batch_size = context_ids_batch.shape[0]
            h_t = torch.zeros(batch_size, HIDDEN_DIM).to(device)
            c_t = torch.zeros(batch_size, HIDDEN_DIM).to(device)

            # Initial "previous item" embedding is zeros
            # prev_item_emb = torch.zeros(batch_size, EMBEDDING_DIM).to(device) # Not strictly needed if we step through context

            # Process the context sequence step-by-step to build up LSTM state
            for step in range(context_ids_batch.shape[1]):  # up to max context length in batch
                movie_ids_at_step = context_ids_batch[:, step]  # (batch,)

                # Build embeddings for this step's movie IDs
                # Note: We must handle padding (0) by mapping to a zero vector
                step_embs_list = []
                for mid in movie_ids_at_step:
                    mid_item = mid.item()
                    if mid_item == 0: # Padding
                        step_embs_list.append(torch.zeros(EMBEDDING_DIM).to(device))
                    else:
                        step_embs_list.append(movie_id_embeddings.get(mid_item, torch.zeros(EMBEDDING_DIM).to(device)))
                
                step_embs = torch.stack(step_embs_list)

                # Pass through the generator LSTMCell
                # This warms up h_t and c_t
                _, (h_t, c_t) = generator.forward(
                    dummy_user_state.expand(batch_size, -1),
                    step_embs,
                    (h_t, c_t)
                )

            # Use the final hidden state to predict the TARGET item
            action_logits = generator.output_layer(h_t)  # (batch, VOCAB_SIZE)
            loss = criterion(action_logits, target_ids_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_epoch_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch}/{NUM_EPOCHS}, Average Loss: {avg_epoch_loss:.4f}")

    print("\nPre-training finished.")

    # --- CRITICAL: Resize output layer to match Kronos (40 candidates) ---
    print("Resizing generator output layer to 40 candidates for Kronos...")
    generator.output_layer = nn.Linear(HIDDEN_DIM, 40).to(device)

    # Ensure directory exists and save
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(generator.state_dict(), MODEL_SAVE_PATH)
    print(f"Pre-trained BC Generator saved to {MODEL_SAVE_PATH}")
