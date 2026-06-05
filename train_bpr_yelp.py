#!/usr/bin/env python3
"""
train_bpr_yelp.py — Train LightFM BPR model on Yelp dataset.

Uses 128 components (sized for large catalog) and 100 epochs.
Implicit positives: rating >= 4.0.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sp
import joblib
import os

from lightfm import LightFM
from lightfm.data import Dataset

TRAIN_PATH  = "data/processed/yelp_train_df.csv"
MODEL_OUT   = "artifacts/yelp_bpr_model.pkl"
MAPPING_OUT = "artifacts/yelp_bpr_dataset_mapping.pkl"

def build_interaction_matrix(df, dataset):
    """Build implicit positive interactions (rating >= 4.0)."""
    pos_df = df[df["rating"] >= 4.0][["userId", "itemId"]]
    (interactions, weights) = dataset.build_interactions(
        pos_df.itertuples(index=False, name=None)
    )
    return interactions

def main():
    print("Loading Yelp training data...")
    if not os.path.exists(TRAIN_PATH):
        print(f"ERROR: {TRAIN_PATH} not found. Run prepare_yelp_data.py first!")
        return

    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TRAIN_PATH.replace('train', 'test'))
    users = pd.concat([train_df, test_df])["userId"].unique().tolist()
    items = pd.concat([train_df, test_df])["itemId"].unique().tolist()

    print(f"Num users: {len(users):,}, Num items: {len(items):,}")

    dataset = Dataset()
    dataset.fit(users=users, items=items)

    print("Building interaction matrix (implicit positives rating>=4.0)...")
    interactions = build_interaction_matrix(train_df, dataset)

    print("Training LightFM model on Yelp...")
    # WARP loss optimizes top-K ranking (better Recall@40 than BPR)
    model = LightFM(loss="warp", no_components=128, random_state=42)

    model.fit(
        interactions,
        epochs=100,
        num_threads=8,
        verbose=True
    )

    os.makedirs("artifacts", exist_ok=True)
    print(f"Saving model to {MODEL_OUT} and mapping to {MAPPING_OUT}...")
    joblib.dump(model, MODEL_OUT)
    joblib.dump(dataset, MAPPING_OUT)
    print("✅ Done.")

if __name__ == "__main__":
    main()
