# train_bpr_amazon.py

import pandas as pd
import numpy as np
import scipy.sparse as sp
import joblib
import os

from lightfm import LightFM
from lightfm.data import Dataset

TRAIN_PATH = "data/processed/amazon_train_df.csv"
MODEL_OUT = "artifacts/amazon_bpr_model.pkl"
MAPPING_OUT = "artifacts/amazon_bpr_dataset_mapping.pkl"

def build_interaction_matrix(df, dataset):
    """
    Build a sparse user-item interaction matrix from explicit ratings
    by treating them as implicit feedback (1 if rating >= 4.0).
    """
    # implicit positives (Amazon prep already filtered for >= 4.0, but we'll be safe)
    pos_df = df[df["rating"] >= 4.0][["userId", "itemId"]]

    (interactions, weights) = dataset.build_interactions(
        pos_df.itertuples(index=False, name=None)
    )
    return interactions

def main():
    print("Loading Amazon training data...")
    if not os.path.exists(TRAIN_PATH):
        print(f"ERROR: Could not find {TRAIN_PATH}. Run prepare_amazon_data.py first!")
        return
        
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TRAIN_PATH.replace('train', 'test'))
    users = pd.concat([train_df, test_df])["userId"].unique().tolist()
    items = pd.concat([train_df, test_df])["itemId"].unique().tolist()

    print(f"Num users: {len(users)}, Num items: {len(items)}")

    dataset = Dataset()
    dataset.fit(users=users, items=items)

    print("Building interaction matrix (implicit positives rating>=4.0)...")
    interactions = build_interaction_matrix(train_df, dataset)

    print("Training LightFM BPR model on Amazon (CDs and Vinyl)...")
    # Upgraded for 202K-item catalog: 128 components (was 64), 100 epochs (was 30)
    model = LightFM(loss="bpr", no_components=128, random_state=42)

    model.fit(
        interactions,
        epochs=100,
        num_threads=8,
        verbose=True
    )

    if not os.path.exists("artifacts"):
        os.makedirs("artifacts")

    print(f"Saving model to {MODEL_OUT} and mapping to {MAPPING_OUT}...")
    joblib.dump(model, MODEL_OUT)
    joblib.dump(dataset, MAPPING_OUT)
    print("Done.")

if __name__ == "__main__":
    main()
