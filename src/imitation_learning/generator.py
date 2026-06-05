# # project_prometheus/src/imitation_learning/generator.py

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class SlateGenerator(nn.Module):
#     """
#     The Generator (our RL Agent) that learns to sequentially build a 10-item slate.
#     It uses an LSTM to keep track of the items already selected in the slate.
#     """
#     def __init__(self, state_size, embedding_dim, hidden_dim, num_candidates):
#         super(SlateGenerator, self).__init__()
#         self.state_size = state_size
#         self.embedding_dim = embedding_dim
#         self.hidden_dim = hidden_dim
#         self.num_candidates = num_candidates # e.g., 40 (20 precision + 20 discovery)

#         # --- Model Architecture ---
#         # The input to the LSTM at each step will be the user's state vector
#         # combined with the embedding of the previously selected item.
#         self.lstm_input_size = state_size + embedding_dim

#         self.lstm = nn.LSTMCell(self.lstm_input_size, self.hidden_dim)
        
#         # The output layer predicts the next best item from the candidate pool
#         self.output_layer = nn.Linear(self.hidden_dim, self.num_candidates)

#     def forward(self, user_state_vec, prev_item_embedding, hidden_state):
#         """
#         Performs one step of the slate generation process.
        
#         Args:
#             user_state_vec (torch.Tensor): The user's state vector, shape (batch_size, state_size).
#             prev_item_embedding (torch.Tensor): The embedding of the item chosen at the previous step.
#                                                 Shape (batch_size, embedding_dim).
#             hidden_state (tuple): The (hidden, cell) state of the LSTM.
        
#         Returns:
#             action_logits (torch.Tensor): Logits over the candidate items, shape (batch_size, num_candidates).
#             new_hidden_state (tuple): The updated LSTM state.
#         """
#         # Combine the user state and the previous item's embedding
#         lstm_input = torch.cat([user_state_vec, prev_item_embedding], dim=1)
        
#         # Pass through the LSTM cell
#         new_hidden_state = self.lstm(lstm_input, hidden_state)
        
#         # The hidden state of the LSTM is used to predict the next action
#         h_t, c_t = new_hidden_state
#         action_logits = self.output_layer(h_t)
        
#         return action_logits, new_hidden_state

#     def choose_actions(self, user_state_vec, candidate_embeddings, slate_size=10):
#         """
#         Generates a full slate of 10 actions (item indices from the candidate pool).
#         """
#         batch_size = user_state_vec.shape[0]
#         device = user_state_vec.device
        
#         # Initialize LSTM state and the first "previous item" embedding (e.g., with zeros)
#         h_t = torch.zeros(batch_size, self.hidden_dim).to(device)
#         c_t = torch.zeros(batch_size, self.hidden_dim).to(device)
#         prev_item_emb = torch.zeros(batch_size, self.embedding_dim).to(device)
        
#         all_log_probs = []
#         chosen_actions = []

#         for _ in range(slate_size):
#             action_logits, (h_t, c_t) = self.forward(user_state_vec, prev_item_emb, (h_t, c_t))
            
#             # Convert logits to probabilities
#             action_probs = F.softmax(action_logits, dim=1)
            
#             # Create a distribution object to sample from
#             dist = torch.distributions.Categorical(action_probs)
            
#             # Sample an action (the index of the chosen candidate item)
#             action = dist.sample() # Shape: (batch_size)
            
#             # Store the log probability of the chosen action (needed for training)
#             all_log_probs.append(dist.log_prob(action))
#             chosen_actions.append(action)
            
#             # Get the embedding of the chosen item to be the next input
#             # We use `gather` for efficient indexing across the batch
#             action_indices = action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.embedding_dim)
#             prev_item_emb = torch.gather(candidate_embeddings, 1, action_indices).squeeze(1)

#         return torch.stack(chosen_actions, dim=1), torch.stack(all_log_probs, dim=1)


# src/imitation_learning/generator.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlateGenerator(nn.Module):
    """
    The Generator (RL Agent) that sequentially builds a 10-item slate.
    Uses an LSTM to track items already selected.

    Fixes applied:
      1. masked_fill(float('-inf')) — dtype-safe exact zero masking
      2. Assertion: slate_size <= num_candidates — guards against silent NaN
      3. deterministic flag — argmax at eval, sample at train
      4. Item masking — no duplicate candidates in one slate
      5. h_state/c_state rename in choose_actions — clean scope separation
      6. prev_item_emb detached — gradient guard on embedding table
    """

    def __init__(self, state_size, embedding_dim, hidden_dim, num_candidates):
        super(SlateGenerator, self).__init__()
        self.state_size      = state_size
        self.embedding_dim   = embedding_dim
        self.hidden_dim      = hidden_dim
        self.num_candidates  = num_candidates

        self.lstm_input_size = state_size + embedding_dim
        self.lstm            = nn.LSTMCell(self.lstm_input_size, self.hidden_dim)
        self.output_layer    = nn.Linear(self.hidden_dim, self.num_candidates)

    def forward(self, user_state_vec, prev_item_embedding, hidden_state):
        """
        One step of slate generation.

        Args:
            user_state_vec     : (batch, state_size)
            prev_item_embedding: (batch, embedding_dim)
            hidden_state       : (h, c) each (batch, hidden_dim)

        Returns:
            action_logits    : (batch, num_candidates)
            new_hidden_state : (h, c)
        """
        lstm_input       = torch.cat([user_state_vec, prev_item_embedding], dim=1)
        new_hidden_state = self.lstm(lstm_input, hidden_state)
        h_t, _           = new_hidden_state
        action_logits    = self.output_layer(h_t)
        return action_logits, new_hidden_state

    def choose_actions(
        self,
        user_state_vec,
        candidate_embeddings,
        slate_size=10,
        deterministic=False,
    ):
        """
        Generate a full slate of slate_size items from the candidate pool.

        Args:
            user_state_vec       : (batch, state_size)
            candidate_embeddings : (batch, num_candidates, embedding_dim)
            slate_size           : number of items to select (default 10)
            deterministic        : argmax at eval, sample at train

        Returns:
            chosen_actions : (batch, slate_size) — indices into candidate pool
            all_log_probs  : (batch, slate_size) — log probs of chosen actions
        """
        assert slate_size <= self.num_candidates, (
            f'slate_size ({slate_size}) cannot exceed '
            f'num_candidates ({self.num_candidates})'
        )

        batch_size    = user_state_vec.shape[0]
        device        = user_state_vec.device

        h_state       = torch.zeros(batch_size, self.hidden_dim,    device=device)
        c_state       = torch.zeros(batch_size, self.hidden_dim,    device=device)
        prev_item_emb = torch.zeros(batch_size, self.embedding_dim, device=device)

        # Tracks chosen positions — masked to -inf before softmax
        chosen_mask    = torch.zeros(batch_size, self.num_candidates, device=device)
        all_log_probs  = []
        chosen_actions = []

        for _ in range(slate_size):
            action_logits, (h_state, c_state) = self.forward(
                user_state_vec, prev_item_emb, (h_state, c_state)
            )

            # Exact zero probability for already-chosen items (dtype-safe)
            masked_logits = action_logits.masked_fill(
                chosen_mask.bool(), float('-inf')
            )
            action_probs = F.softmax(masked_logits, dim=1)

            if deterministic:
                # Greedy argmax — stable eval metrics, ties broken by lowest index
                action   = action_probs.argmax(dim=1)
                log_prob = torch.zeros(batch_size, device=device)  # unused at eval
            else:
                # Stochastic sample — exploration during training
                dist     = torch.distributions.Categorical(action_probs)
                action   = dist.sample()
                log_prob = dist.log_prob(action)

            all_log_probs.append(log_prob)
            chosen_actions.append(action)

            # Mark chosen position — will be -inf on next step
            chosen_mask.scatter_(1, action.unsqueeze(1), 1.0)

            # Chosen item embedding → next LSTM input
            # .detach() prevents REINFORCE gradient from flowing into
            # the candidate embedding table (gradient guard for future-proofing)
            action_idx    = action.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, self.embedding_dim
            )
            prev_item_emb = torch.gather(
                candidate_embeddings, 1, action_idx
            ).squeeze(1).detach()

        return (
            torch.stack(chosen_actions, dim=1),   # (batch, slate_size)
            torch.stack(all_log_probs,  dim=1),   # (batch, slate_size)
        )
