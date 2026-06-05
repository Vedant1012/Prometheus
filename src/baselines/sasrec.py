#!/usr/bin/env python3
"""
src/baselines/sasrec.py — Self-Attentive Sequential Recommendation

Reference: Kang & McAuley, "Self-Attentive Sequential Recommendation", ICDM 2018.

Architecture:
  - Item embedding layer
  - Positional embedding
  - L causal self-attention blocks (multi-head attention + FFN)
  - Prediction: dot product of final hidden state with item embeddings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_dim, dropout_rate):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        # inputs: (B, S, D)
        outputs = self.dropout2(self.conv2(self.relu(
            self.dropout1(self.conv1(inputs.transpose(-1, -2)))
        )))
        outputs = outputs.transpose(-1, -2)  # (B, S, D)
        return outputs


class SASRec(nn.Module):
    """
    Self-Attentive Sequential Recommendation model.

    Args:
        num_items:   total number of unique items (0 is padding)
        max_seq_len: maximum sequence length
        hidden_dim:  embedding / hidden size
        num_heads:   number of attention heads
        num_blocks:  number of self-attention blocks
        dropout:     dropout rate
    """

    def __init__(self, num_items, max_seq_len=50, hidden_dim=128,
                 num_heads=2, num_blocks=2, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.hidden_dim = hidden_dim

        # +1 for padding index 0
        self.item_emb = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)
        self.emb_dropout = nn.Dropout(p=dropout)

        # Self-attention blocks
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        for _ in range(num_blocks):
            self.attention_layernorms.append(nn.LayerNorm(hidden_dim, eps=1e-8))
            self.attention_layers.append(
                nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout,
                                      batch_first=True)
            )
            self.forward_layernorms.append(nn.LayerNorm(hidden_dim, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(hidden_dim, dropout))

        self.last_layernorm = nn.LayerNorm(hidden_dim, eps=1e-8)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids):
        """
        Args:
            input_ids: (B, S) tensor of item indices (0-padded from left)

        Returns:
            log_feats: (B, S, D) — hidden representations at each position
        """
        B, S = input_ids.shape
        device = input_ids.device

        # Causal mask: position i can only attend to positions <= i
        # True = masked (cannot attend)
        causal_mask = torch.triu(
            torch.ones(S, S, device=device, dtype=torch.bool), diagonal=1
        )

        # Embeddings
        seqs = self.item_emb(input_ids)  # (B, S, D)
        positions = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        seqs = seqs + self.pos_emb(positions)
        seqs = self.emb_dropout(seqs)

        # Mask padding positions
        padding_mask = (input_ids == 0)  # (B, S) — True where padded
        float_mask = (~padding_mask).float().unsqueeze(-1)  # (B, S, 1) to explicitly zero out padded states

        # Self-attention blocks
        for i in range(len(self.attention_layers)):
            seqs_norm = self.attention_layernorms[i](seqs)
            # Original SASRec uses ONLY causal mask inside attention, relying on float_mask to kill padding leakage.
            # Passing key_padding_mask to PyTorch's MultiheadAttention with causal masks causes rows to be completely 
            # masked out (-inf), leading to NaN softmax outputs that ruin the backward pass gradients.
            attn_out, _ = self.attention_layers[i](
                seqs_norm, seqs_norm, seqs_norm,
                attn_mask=causal_mask,
            )
            
            seqs = seqs + attn_out  # Residual
            seqs = seqs * float_mask # Kill NaNs / leakage

            seqs_norm = self.forward_layernorms[i](seqs)
            ff_out = self.forward_layers[i](seqs_norm)
            
            seqs = seqs + ff_out    # Residual
            seqs = seqs * float_mask # Kill NaNs / leakage

        log_feats = self.last_layernorm(seqs)  # (B, S, D)
        return log_feats

    def predict(self, input_ids, candidate_ids=None):
        """
        Score items given a sequence.

        Args:
            input_ids:     (B, S) — input sequence
            candidate_ids: (B, C) or None — if provided, score only these items
                           If None, score all items.

        Returns:
            scores: (B, C) or (B, num_items+1) logits
        """
        log_feats = self.forward(input_ids)         # (B, S, D)
        final_feat = log_feats[:, -1, :]            # (B, D) — last position

        if candidate_ids is not None:
            # Score specific candidates
            cand_embs = self.item_emb(candidate_ids)  # (B, C, D)
            scores = torch.bmm(cand_embs, final_feat.unsqueeze(-1)).squeeze(-1)  # (B, C)
        else:
            # Score all items
            scores = final_feat @ self.item_emb.weight.T  # (B, num_items+1)

        return scores
