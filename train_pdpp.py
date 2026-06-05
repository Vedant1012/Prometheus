import os, sys, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.abspath("src"))

from src.imitation_learning.pdpp import PDPPModel, STATE_DIM, EMBEDDING_DIM, NUM_CANDIDATES
from environments.slate_env import SlateRecSimEnvironment
from environments.slate_env_ml1m import SlateRecSimEnvironmentML1M

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset",    default="25m", choices=["25m", "1m"])
parser.add_argument("--epochs",     default=80,  type=int)
parser.add_argument("--batch_size", default=256, type=int)
parser.add_argument("--lr",         default=1e-3, type=float)
parser.add_argument("--hidden_dim", default=128, type=int)
parser.add_argument("--ckpt_dir",   default="artifacts/")
parser.add_argument("--seed",       default=42,  type=int)
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | Dataset: ML-{args.dataset}")

# ── Dataset ───────────────────────────────────────────────────────────────────
BC_DATA_PATH = {
    "25m": "artifacts/bc_training_data_25m_v4.pkl",
    "1m":  "artifacts/bc_training_data_ml1m.pkl",
}[args.dataset]

print(f"Loading BC training data from {BC_DATA_PATH}...")
with open(BC_DATA_PATH, "rb") as f:
    bc_data = pickle.load(f)

# Inspect structure — adjust field names if needed
sample = bc_data[0]
print(f"  Sample type: {type(sample)}")
print(f"  Total episodes: {len(bc_data):,}")

class PDPPDataset(Dataset):
    """
    Memory-efficient version: stores raw arrays only.
    Embedding lookup happens in __getitem__, not __init__.
    
    Memory: ~200 MB instead of 6.1 GB.
    """
    def __init__(self, bc_data, movie_embeddings):
        # Convert embedding dict → numpy matrix for fast index lookup
        # {movie_id: embed} → sorted array + id-to-index map
        self.movie_ids   = np.array(sorted(movie_embeddings.keys()), dtype=np.int32)
        self.embed_matrix = np.array(
            [movie_embeddings[mid] for mid in self.movie_ids],
            dtype=np.float32
        )  # (n_movies, 384) — ~91 MB, shared across all samples
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Store ONLY raw lightweight data — no tensor expansion
        self.states      = []   # list of np.array(389)
        self.cand_ids    = []   # list of list[40 ints]
        self.chosen_idxs = []   # list of int

        skipped = 0
        for state_vec, candidate_ids, chosen_idx in bc_data:
            if not (0 <= chosen_idx < NUM_CANDIDATES):
                skipped += 1
                continue
            self.states.append(state_vec.astype(np.float32))
            self.cand_ids.append(candidate_ids[:NUM_CANDIDATES])
            self.chosen_idxs.append(chosen_idx)

        # Convert states to contiguous array for fast slicing
        self.states = np.array(self.states, dtype=np.float32)  # (N, 389) ~144 MB

        print(f"  Valid samples: {len(self.chosen_idxs):,} | Skipped: {skipped:,}")
        print(f"  Dataset RAM:   states={self.states.nbytes/1e6:.0f}MB  "
              f"embeds={self.embed_matrix.nbytes/1e6:.0f}MB")

    def __len__(self):
        return len(self.chosen_idxs)

    def __getitem__(self, idx):
        # Embedding lookup happens HERE — only for one sample at a time
        cand_embeds = np.zeros((NUM_CANDIDATES, EMBEDDING_DIM), dtype=np.float32)
        for i, cid in enumerate(self.cand_ids[idx]):
            embed_idx = self.id_to_idx.get(cid, -1)
            if embed_idx >= 0:
                cand_embeds[i] = self.embed_matrix[embed_idx]
            # unknown items stay as zero vector

        return {
            'state':   torch.from_numpy(self.states[idx]),
            'cands':   torch.from_numpy(cand_embeds),
            'pos_idx': [self.chosen_idxs[idx]],
        }


def collate_fn(batch):
    """Custom collate — pos_idx varies in length, keep as list."""
    states  = torch.stack([b['state'] for b in batch])
    cands   = torch.stack([b['cands'] for b in batch])
    pos_idx = [b['pos_idx'] for b in batch]
    return states, cands, pos_idx


# ── Load environment for embeddings ───────────────────────────────────────────
print("Loading environment for embeddings...")
if args.dataset == "25m":
    env = SlateRecSimEnvironment()
else:
    env = SlateRecSimEnvironmentML1M()
movie_embeddings = env.movie_embeddings   # {movie_id: np.array(384)}

del env   # ← free ~2 GB of train_df/test_df/user data we don't need
import gc; gc.collect()
print("Environment freed from memory")

dataset    = PDPPDataset(bc_data, movie_embeddings)
dataloader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate_fn,
                        num_workers=0)

# ── Model + Optimizer ─────────────────────────────────────────────────────────
model     = PDPPModel(hidden_dim=args.hidden_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"PDPPModel parameters: {total_params:,}")

# ── Loss function ─────────────────────────────────────────────────────────────
def dpp_log_likelihood(L_batch, pos_indices_batch):
    """
    Batched DPP log-likelihood: log P(Y) = log det(L_Y) - log det(L + I)
    
    Since |Y| = 1 for all samples in this BC dataset:
      - det(L_Y) is simply L_{i,i}
      - L + I uses batched cholesky directly
    This completely eliminates loop-based GPU kernel queues which crashed WSL.
    """
    B = L_batch.shape[0]
    
    # Extract the single index per batch
    Y = torch.tensor([idx[0] for idx in pos_indices_batch], dtype=torch.long, device=L_batch.device)
    
    # Extract L_{i,i} via batched advanced indexing
    batch_idx = torch.arange(B, device=L_batch.device)
    L_Y_val   = L_batch[batch_idx, Y, Y]            # (B,)
    logdet_LY = torch.log(L_Y_val + 1e-8)
    
    # Batched log det(L + I)
    eps_L = 1e-5 * torch.eye(L_batch.shape[-1], device=L_batch.device)
    # L_batch is (B, N, N), eps_L is (N, N) -- broadcasts automatically
    L_I = L_batch + eps_L
    
    # Batched Cholesky: takes (B, N, N) and returns (B, N, N)
    # Move to CPU to bypass WSL2 DirectX magma kernel panic on batched CUDA ops
    try:
        chol_LI = torch.linalg.cholesky(L_I.cpu()).to(L_I.device)
    except torch.linalg.LinAlgError:
        # Fallback to pseudo-determinant/svd if heavily degenerate
        svd_vals = torch.linalg.svdvals(L_I.cpu()).to(L_I.device)
        logdet_LI = torch.log(svd_vals + 1e-8).sum(-1)
        sample_losses = -(logdet_LY - logdet_LI)
        return sample_losses.mean()

    # Sum of log of diagonals
    diagonals = torch.diagonal(chol_LI, dim1=-2, dim2=-1)
    logdet_LI = 2.0 * diagonals.log().sum(-1)       # (B,)
    
    # Negative log likelihood (mean over batch)
    sample_losses = -(logdet_LY - logdet_LI)
    return sample_losses.mean()

# ── Training loop ─────────────────────────────────────────────────────────────
print(f"\nTraining PDPP for {args.epochs} epochs...")
best_loss = float('inf')

for epoch in range(1, args.epochs + 1):
    model.train()
    epoch_losses = []

    for states, cands, pos_idx in tqdm(dataloader,
                                        desc=f"Epoch {epoch}/{args.epochs}",
                                        leave=False):
        states = states.to(device)
        cands  = cands.to(device)

        L, _ = model.compute_L_kernel(states, cands)   # (B, N, N)

        loss  = dpp_log_likelihood(L, pos_idx)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        epoch_losses.append(loss.item())

    scheduler.step()

    avg_loss = np.mean(epoch_losses)
    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    # Save best checkpoint
    if avg_loss < best_loss:
        best_loss = avg_loss
        ckpt_path = os.path.join(
            args.ckpt_dir,
            f"pdpp_ml{args.dataset}_best.pt"
        )
        torch.save({
            'epoch':       epoch,
            'model_state': model.state_dict(),
            'loss':        best_loss,
            'args':        vars(args),
        }, ckpt_path)

# Save final checkpoint
final_path = os.path.join(args.ckpt_dir, f"pdpp_ml{args.dataset}_final.pt")
torch.save({
    'epoch':       args.epochs,
    'model_state': model.state_dict(),
    'loss':        avg_loss,
    'args':        vars(args),
}, final_path)

print(f"\n✅ Training complete.")
print(f"   Best loss:  {best_loss:.4f}")
print(f"   Best ckpt:  {ckpt_path}")
print(f"   Final ckpt: {final_path}")
