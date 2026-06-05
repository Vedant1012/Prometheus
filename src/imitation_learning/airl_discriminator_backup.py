# # project_prometheus/src/imitation_learning/airl_discriminator.py

# import torch
# import torch.nn as nn
# import joblib
# import numpy as np

# class AIRLDiscriminator(nn.Module):
#     """
#     An AIRL discriminator that learns a reward function r(s,a) and a state-value
#     function V(s) to guide the generator.
#     """
#     def __init__(self, state_size, embedding_dim, hidden_dim):
#         super(AIRLDiscriminator, self).__init__()

#         self.state_size = state_size
#         self.embedding_dim = embedding_dim

#         # --- Movie Embeddings ---
#         print("AIRL Discriminator: Loading movie embeddings...")
#         self.movie_embeddings = joblib.load('artifacts/movie_embeddings.pkl')
#         print("AIRL Discriminator: Embeddings loaded.")

#         # --- Network Architecture ---
#         # The network takes a state and an action (item embedding) as input
#         input_dim = state_size + embedding_dim

#         self.base_network = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.LeakyReLU(0.2),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.LeakyReLU(0.2)
#         )
        
#         # --- TWO OUTPUT HEADS ---
#         # 1. The reward head learns the direct reward r(s,a)
#         self.reward_head = nn.Linear(hidden_dim, 1)
        
#         # 2. The value head learns the state potential V(s)
#         self.value_head = nn.Linear(hidden_dim, 1)

#     def get_action_embedding(self, action_movie_ids, device):
#         """Helper to convert a batch of movie IDs to a batch of embeddings."""
#         batch_size = action_movie_ids.shape[0]
#         embeddings = torch.zeros(batch_size, self.embedding_dim).to(device)

#         for i in range(batch_size):
#             movie_id = action_movie_ids[i].item()
#             if movie_id in self.movie_embeddings:
#                 embeddings[i] = torch.FloatTensor(self.movie_embeddings[movie_id])
        
#         return embeddings

#     def forward(self, state, action_embedding):
#         """
#         Takes a state and an action's embedding and returns the learned reward
#         and value components.
#         """
#         # Concatenate state and action embedding
#         input_vec = torch.cat([state, action_embedding], dim=1)
        
#         # Get the base network output
#         base_output = self.base_network(input_vec)

#         # Calculate reward and value from the two heads
#         reward = self.reward_head(base_output)
#         value = self.value_head(base_output)
        
#         return reward, value

#     def get_reward(self, state, action_embedding, next_state, next_action_embedding, gamma=0.99):
#         """
#         Calculates the full shaped reward using the AIRL formulation:
#         r_shaped = r(s,a) + gamma * V(s') - V(s)
#         """
#         r_s_a, v_s = self.forward(state, action_embedding)
#         _, v_s_next = self.forward(next_state, next_action_embedding)

#         return r_s_a + (gamma * v_s_next) - v_s



# Version 2
# project_prometheus/src/imitation_learning/airl_discriminator.py (Upgraded for Kronos)

# project_prometheus/src/imitation_learning/airl_discriminator.py (Final Kronos Version)

import torch
import torch.nn as nn
import joblib
import numpy as np

class AIRLDiscriminator(nn.Module):
    """
    A context-aware discriminator for AIRL. It learns a reward function r(s, a | context).
    It is composed of three networks:
    - g(s, a, context): The reward function approximator.
    - h(s): The potential function (shaping term).
    - A shared embedding layer for actions (movie IDs).
    """
    def __init__(self, state_size, embedding_dim, hidden_dim, gamma=0.99):
        super(AIRLDiscriminator, self).__init__()

        self.embedding_dim = embedding_dim
        self.gamma = gamma
        
        # Input size now includes state, action, and the new slate context
        reward_net_input_dim = state_size + embedding_dim + embedding_dim

        # Reward network g(s, a, context)
        self.g = nn.Sequential(
            nn.Linear(reward_net_input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1)
        )

        # Potential function h(s)
        self.h = nn.Sequential(
            nn.Linear(state_size, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1)
        )

        # Shared movie embeddings
        print("AIRL Discriminator: Loading movie embeddings...")
        self.movie_embeddings = joblib.load('artifacts/movie_embeddings.pkl')
        # Add a zero embedding for padding/unknown items
        self.movie_embeddings[0] = np.zeros(self.embedding_dim)
        print("AIRL Discriminator: Embeddings loaded.")

    def get_action_embedding(self, action_movie_ids, device):
        """Converts a batch of movie IDs into their SBERT embeddings."""
        embeddings = [self.movie_embeddings.get(mid.item(), self.movie_embeddings[0]) for mid in action_movie_ids]
        return torch.FloatTensor(np.array(embeddings)).to(device)

    def forward(self, state, action_embedding, slate_context):
        """
        Calculates the full AIRL discriminator logits and the generator's reward.
        The discriminator is trained on a shaped reward for stability, while the
        generator is trained on the simpler, unshaped reward.
        """
        
        input_vec = torch.cat([state, action_embedding, slate_context], dim=1)
        
        # Raw component of the reward from the reward network g(s, a, context)
        r = self.g(input_vec)
        
        # Potential values from the shaping network h(s)
        phi = self.h(state)
        
        # The shaping term for the discriminator's objective
        shaping_term = (self.gamma * phi) - phi
        
        # The full logits for the discriminator's loss (shaped objective)
        discriminator_logits = r + shaping_term
        
        # The reward for the generator is the unshaped, "true" reward component
        generator_reward = r
        
        return discriminator_logits, generator_reward