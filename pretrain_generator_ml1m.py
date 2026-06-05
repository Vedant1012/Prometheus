# pretrain_generator_ml1m.py

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import joblib
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.imitation_learning.generator import SlateGenerator  # [file:38]

# --- 1. CONFIGURATION ---

NUM_EPOCHS = 20
LEARNING_RATE = 3e-4
BATCH_SIZE = 256

STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
SLATE_SIZE = 10

EXPERT_SLATES_PATH = "artifacts/expert_slates_ml1m.csv"
MODEL_SAVE_PATH = "artifacts/models_act2/bc_baseline_agent_ml1m.pth"


# --- 2. DATASET AND COLLATE FUNCTION ---

class SlateImitationDataset(Dataset):
    """
    For each expert slate [i1, ..., i10], create (context, target) pairs:
    ([i1], i2), ([i1, i2], i3), ..., ([i1,...,i9], i10).
    """

    def __init__(self, slates_tensor: torch.LongTensor):
        self.examples = []
        for slate in slates_tensor:
            # slate: [SLATE_SIZE]
            for i in range(1, SLATE_SIZE):
                context = slate[:i]
                target = slate[i]
                self.examples.append((context, target))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        context, target = self.examples[idx]
        return context, target


def collate_fn(batch):
    contexts, targets = zip(*batch)
    padded_contexts = pad_sequence(contexts, batch_first=True, padding_value=0)
    targets_tensor = torch.stack(targets, dim=0)
    return padded_contexts, targets_tensor


# --- 3. MAIN PRETRAINING SCRIPT ---

if __name__ == "__main__":
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    slates_df = pd.read_csv(EXPERT_SLATES_PATH)
    expert_slates = slates_df["slate"].apply(
        lambda x: [int(i) for i in x.split()]
    ).tolist()

    # Dynamic vocab: max movieId + 1
    all_ids = [mid for slate in expert_slates for mid in slate]
    max_id = max(all_ids)
    VOCAB_SIZE = max_id + 1
    print(f"Max movieId in expert slates: {max_id}, using VOCAB_SIZE={VOCAB_SIZE}")

    expert_slates_tensor = torch.LongTensor(expert_slates)
    dataset = SlateImitationDataset(expert_slates_tensor)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )
    print(f"Created imitation dataset with {len(dataset)} examples.")

    # Generator with full vocab head during BC
    generator = SlateGenerator(
        STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, VOCAB_SIZE
    ).to(device)

    # Load ML-1M movie embeddings directly
    print("Loading ML-1M movie embeddings for BC...")
    movie_embeddings = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
    movie_id_embeddings = {
        mid: torch.FloatTensor(emb).to(device) for mid, emb in movie_embeddings.items()
    }
    print("Embeddings loaded.")

    optimizer = optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("Starting Generator pre-training (Behavioral Cloning) on ML-1M...")

    dummy_user_state = torch.zeros(1, STATE_SIZE).to(device)

    for epoch in range(1, NUM_EPOCHS + 1):
        total_loss = 0.0
        for context_ids_batch, target_ids_batch in tqdm(
            dataloader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"
        ):
            optimizer.zero_grad()

            context_ids_batch = context_ids_batch.to(device)  # [B, T]
            target_ids_batch = target_ids_batch.to(device)    # [B]

            batch_size, seq_len = context_ids_batch.shape

            # Initialize LSTM state
            ht = torch.zeros(batch_size, HIDDEN_DIM).to(device)
            ct = torch.zeros(batch_size, HIDDEN_DIM).to(device)

            # Warm up LSTM over the context sequence
            for step in range(seq_len):
                movie_ids_at_step = context_ids_batch[:, step]  # [B]

                step_embs = []
                for mid in movie_ids_at_step:
                    mid_item = mid.item()
                    if mid_item == 0:
                        step_embs.append(torch.zeros(EMBEDDING_DIM).to(device))
                    else:
                        step_embs.append(
                            movie_id_embeddings.get(
                                mid_item,
                                torch.zeros(EMBEDDING_DIM).to(device),
                            )
                        )
                step_embs = torch.stack(step_embs, dim=0)  # [B, EMBEDDING_DIM]

                # Forward step (we only care about final ht)
                _, (ht, ct) = generator.forward(
                    dummy_user_state.expand(batch_size, -1),
                    step_embs,
                    (ht, ct),
                )

            # Use final hidden state to predict next item
            action_logits = generator.output_layer(ht)  # [B, VOCAB_SIZE]
            loss = criterion(action_logits, target_ids_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_epoch_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch}/{NUM_EPOCHS}, Average Loss: {avg_epoch_loss:.4f}")

    # Resize output layer to 40 candidates for Kronos/AIRL
    print("Resizing generator output layer to 40 candidates for ML-1M env...")
    generator.output_layer = nn.Linear(HIDDEN_DIM, 40).to(device)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(generator.state_dict(), MODEL_SAVE_PATH)
    print(f"Pre-trained BC Generator (ML-1M) saved to {MODEL_SAVE_PATH}")
