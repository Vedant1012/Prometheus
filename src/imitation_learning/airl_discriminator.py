# src/imitation_learning/airl_discriminator.py

import torch
import torch.nn as nn
import joblib
import numpy as np


class AIRLDiscriminator(nn.Module):
    """
    Context-aware AIRL discriminator.

    Implements the full AIRL objective (Fu et al., 2018):
        f(s, a, s') = g_θ(s, a, ctx) + γ·h_φ(s') - h_φ(s)
        D(s,a,s') = sigmoid(f(s,a,s') - log π(a|s))

    Fixes applied:
      1. next_state parameter added — shaping term now γ·φ(s') - φ(s)
      2. log_pi subtracted from discriminator logits — true AIRL objective
      3. embedding_path configurable — supports ML-1M and ML-25M
      4. generator_reward returns full f(s,a,s') for policy optimization
    """

    def __init__(
        self,
        state_size,
        embedding_dim,
        hidden_dim,
        gamma=0.99,
        embedding_path='artifacts/movie_embeddings.pkl',
    ):
        super(AIRLDiscriminator, self).__init__()

        self.embedding_dim = embedding_dim
        self.gamma         = gamma

        reward_net_input_dim = state_size + embedding_dim + embedding_dim

        # g(s, a, context) — reward function approximator
        self.g = nn.Sequential(
            nn.Linear(reward_net_input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

        # h(s) — potential function for reward shaping
        self.h = nn.Sequential(
            nn.Linear(state_size, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

        print('AIRL Discriminator: Loading movie embeddings...')
        self.movie_embeddings = joblib.load(embedding_path)
        self.movie_embeddings[0] = np.zeros(self.embedding_dim)
        print('AIRL Discriminator: Embeddings loaded.')

    def get_action_embedding(self, action_movie_ids, device):
        embeddings = [
            self.movie_embeddings.get(mid.item(), self.movie_embeddings[0])
            for mid in action_movie_ids
        ]
        return torch.FloatTensor(np.array(embeddings)).to(device)

    def forward(self, state, action_embedding, slate_context,
                next_state=None, log_pi=None):
        """
        Args:
            state           : (batch, state_size)
            action_embedding: (batch, embedding_dim)
            slate_context   : (batch, embedding_dim)
            next_state      : (batch, state_size) — required for correct shaping
                              if None, shaping term is zero (conservative fallback)
            log_pi          : (batch, 1) — log prob of chosen action under policy
                              if None, vanilla GAN objective (no AIRL correction)

        Returns:
            discriminator_logits : (batch, 1) — for BCEWithLogitsLoss
            generator_reward     : (batch, 1) — f(s,a,s') for policy optimization
        """
        input_vec = torch.cat([state, action_embedding, slate_context], dim=1)
        r         = self.g(input_vec)       # g(s, a, context)
        phi_s     = self.h(state)           # h(s)

        # Shaping term: γ·h(s') - h(s)
        # If next_state unavailable, shaping term = 0 (conservative, documented)
        if next_state is not None:
            phi_next      = self.h(next_state)
            shaping_term  = self.gamma * phi_next - phi_s
        else:
            shaping_term  = torch.zeros_like(phi_s)

        f = r + shaping_term   # full AIRL reward

        # AIRL discriminator logit: f(s,a,s') - log π(a|s)
        if log_pi is not None:
            discriminator_logits = f - log_pi
        else:
            discriminator_logits = f   # falls back to GAIL if log_pi not provided

        # Generator optimizes full shaped reward f(s,a,s')
        generator_reward = f

        return discriminator_logits, generator_reward
