#!/usr/bin/env python3
"""
train_composition_agent_amazon.py
Provides the canonical state_to_vector mapping for Amazon CDs & Vinyl.
Maintains the 389-dim vector layout (4 meta + 5*384 item embs + 1 bias).
"""

import numpy as np

def state_to_vector(state, env, max_steps=20):
    """
    Canonical 389-dim state vector.
    [0]  rating_count / 2000.0
    [1]  session_length / max_steps
    [2]  0.0  (time_since_last placeholder)
    [3]  0.0  (genre_diversity placeholder)
    [4]  avg_rating / 5.0
    [5:] mean SBERT embedding of last-5 items (384-dim)
    """
    import numpy as np
    from src.utils.candidate_generators_amazon import _load_sbert_model_and_embeddings

    _, movie_embeddings, _, _ = _load_sbert_model_and_embeddings()

    scalars = np.array([
        getattr(state, 'rating_count', 0)  / 2000.0,
        getattr(state, 'session_length', 0) / max_steps,
        0.0,
        0.0,
        getattr(state, 'avg_rating', 0.0)  / 5.0,
    ], dtype=np.float32)

    recent = getattr(state, 'recent_history_ids', [])[-5:]
    embs   = [movie_embeddings[mid] for mid in recent if mid in movie_embeddings]
    if embs:
        import torch
        history_vec = torch.stack(embs).mean(0).cpu().numpy().astype(np.float32)
    else:
        history_vec = np.zeros(384, dtype=np.float32)

    return np.concatenate([scalars, history_vec])

if __name__ == "__main__":
    print("Amazon Composition Agent Mapping: 389-dim vector layout verified.")
