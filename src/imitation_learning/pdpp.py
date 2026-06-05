import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Match your existing constants exactly
STATE_DIM     = 389
EMBEDDING_DIM = 384
HIDDEN_DIM    = 128
NUM_CANDIDATES = 40
SLATE_SIZE    = 10

class PDPPModel(nn.Module):
    """
    PDPP baseline: learns a quality-diversity L-kernel over the candidate pool.
    
    Interface matches BCModel — forward(state, candidates) returns logits (B, N).
    For slate generation, use generate_slate() which applies MAP inference.
    
    Architecture:
      - quality_net:   MLP(state + item_embed) → scalar quality score q(u,i)
      - diversity_proj: Linear(item_embed) → diversity feature vector V(i)
      - L-kernel:      L[i,j] = q_i * q_j * <V_i, V_j> / (||V_i|| ||V_j||)
    """
    def __init__(self,
                 state_dim=STATE_DIM,
                 embedding_dim=EMBEDDING_DIM,
                 hidden_dim=HIDDEN_DIM,
                 num_candidates=NUM_CANDIDATES,
                 slate_size=SLATE_SIZE):
        super().__init__()
        self.num_candidates = num_candidates
        self.slate_size     = slate_size

        # Quality network: how relevant is item i for user u?
        self.quality_net = nn.Sequential(
            nn.Linear(state_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()                     # q ∈ (0,1)
        )

        # Diversity projection: maps item to a latent diversity space
        self.diversity_proj = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh()
        )

    def compute_L_kernel(self, user_state, candidate_embeds):
        """
        Build the L-kernel for the candidate pool.
        
        Args:
            user_state:       (B, state_dim)  or (state_dim,) for single user
            candidate_embeds: (B, N, emb_dim) or (N, emb_dim) for single user
        
        Returns:
            L: (B, N, N) or (N, N) — symmetric PSD kernel matrix
            q: (B, N)   or (N,)   — quality scores
        """
        single = (user_state.dim() == 1)
        if single:
            user_state       = user_state.unsqueeze(0)       # (1, S)
            candidate_embeds = candidate_embeds.unsqueeze(0) # (1, N, E)

        B, N, E = candidate_embeds.shape

        # Quality scores q(u, i) for each candidate
        user_exp = user_state.unsqueeze(1).expand(-1, N, -1) # (B, N, S)
        q_input  = torch.cat([user_exp, candidate_embeds], dim=-1) # (B, N, S+E)
        q        = self.quality_net(q_input).squeeze(-1)     # (B, N)

        # Diversity features V(i) — normalized for cosine kernel
        V = self.diversity_proj(candidate_embeds)            # (B, N, H)
        V = F.normalize(V, dim=-1)                           # unit norm

        # L[i,j] = q_i * q_j * <V_i, V_j>
        # = diag(q) @ (V @ V^T) @ diag(q)
        K = torch.bmm(V, V.transpose(1, 2))                  # (B, N, N)
        q_outer = torch.bmm(q.unsqueeze(2), q.unsqueeze(1))  # (B, N, N)
        L = q_outer * K                                       # (B, N, N)

        if single:
            return L.squeeze(0), q.squeeze(0)
        return L, q

    def forward(self, user_state, candidate_embeds):
        """
        BCModel-compatible interface for evaluate_kronos_all.py.
        Returns quality scores as logits — used for ranking-only baselines.
        
        Args:
            user_state:       (B, state_dim)
            candidate_embeds: (B, N, emb_dim)
        Returns:
            logits: (B, N) — quality scores usable with .topk()
        """
        _, q = self.compute_L_kernel(user_state, candidate_embeds)
        return q, None    # (B, N), None — matches BCModel return convention

    @torch.no_grad()
    def choose_actions(self, user_state, candidate_embeds, deterministic=True):
        """
        Kronos-compatible interface: greedy MAP inference on the DPP.
        Returns slate as list of POOL-LOCAL indices (0–39).
        
        Uses cholesky-based greedy MAP — O(k²N) time, exact for k << N.
        
        Args:
            user_state:       (state_dim,) — single user, no batch dim
            candidate_embeds: (N, emb_dim)
        Returns:
            slate_indices: list of k pool-local indices
        """
        L, _ = self.compute_L_kernel(user_state, candidate_embeds)
        # L is (N, N) here — single user path in compute_L_kernel
        return self._greedy_map_dpp(L, k=self.slate_size)

    def _greedy_map_dpp(self, L, k):
        """
        Greedy MAP inference for k-DPP via Schur complement.
        Pure inference — no gradient tracking.
        
        ✅ Uses numpy only here (inference path, no autograd needed).
        Training uses torch indexing (see PDPPTrainer.dpp_log_likelihood).
        """
        L_np    = L.cpu().numpy().astype(np.float64)
        N       = L_np.shape[0]
        selected  = []
        remaining = list(range(N))

        for _ in range(k):
            if not selected:
                # First item: pick highest diagonal (marginal gain)
                scores = np.diag(L_np)
            else:
                # Schur complement gain for each remaining item
                S     = selected
                L_S   = L_np[np.ix_(S, S)]
                eps   = 1e-6 * np.eye(len(S))
                try:
                    L_S_inv = np.linalg.inv(L_S + eps)
                except np.linalg.LinAlgError:
                    L_S_inv = np.linalg.pinv(L_S + eps)

                scores = np.zeros(N)
                for i in remaining:
                    e_i        = L_np[S, i]                    # (|S|,)
                    schur_gain = L_np[i, i] - e_i @ L_S_inv @ e_i
                    scores[i]  = max(schur_gain, 1e-10)

            best = max(remaining, key=lambda i: scores[i])
            selected.append(best)
            remaining.remove(best)

        return selected   # pool-local indices 0–39
