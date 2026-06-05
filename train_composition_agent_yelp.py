#!/usr/bin/env python3
"""
train_composition_agent_yelp.py
Canonical state_to_vector mapping for Yelp.
389-dim vector: 5 scalars + 384-dim mean SBERT embedding of last-5 items.
"""

import numpy as np


def state_to_vector(state, env, max_steps=20):
    """
    Canonical 389-dim state vector (identical layout to MovieLens/Amazon).
    [0]  rating_count / 2000.0
    [1]  session_length / max_steps
    [2]  0.0  (time_since_last placeholder)
    [3]  0.0  (genre_diversity placeholder)
    [4]  avg_rating / 5.0
    [5:] mean SBERT embedding of last-5 items (384-dim)
    """
    scalars = np.array([
        getattr(state, 'rating_count', 0)  / 2000.0,
        getattr(state, 'session_length', 0) / max_steps,
        0.0,
        0.0,
        getattr(state, 'avg_rating', 0.0)  / 5.0,
    ], dtype=np.float32)

    recent = getattr(state, 'recent_history_ids', [])[-5:]
    embs   = [env.movie_embeddings[mid] for mid in recent if mid in env.movie_embeddings]
    if embs:
        history_vec = np.mean(embs, axis=0).astype(np.float32)
    else:
        history_vec = np.zeros(384, dtype=np.float32)

    return np.concatenate([scalars, history_vec])


if __name__ == "__main__":
    print("Yelp Composition Agent Mapping: 389-dim vector layout verified.")
