# train_bpr_ml1m.py

import pandas as pd
import numpy as np
import scipy.sparse as sp
import joblib

from lightfm import LightFM
from lightfm.data import Dataset


TRAIN_PATH = "data_ml1m/processed/train_df.csv"
MODEL_OUT = "artifacts/ml1m_bpr_model.pkl"
MAPPING_OUT = "artifacts/ml1m_bpr_dataset_mapping.pkl"


def build_interaction_matrix(df, dataset):
    """
    Build a sparse user-item interaction matrix from explicit ratings
    by treating them as implicit feedback (1 if rating >= 4.0).
    """
    # implicit positives
    pos_df = df[df["rating"] >= 4.0][["userId", "movieId"]]

    (interactions, weights) = dataset.build_interactions(
        pos_df.itertuples(index=False, name=None)
    )
    return interactions


def main():
    print("Loading ML-1M training data...")
    train_df = pd.read_csv(TRAIN_PATH)

    users = train_df["userId"].unique().tolist()
    items = train_df["movieId"].unique().tolist()

    print(f"Num users: {len(users)}, Num items: {len(items)}")

    dataset = Dataset()
    dataset.fit(users=users, items=items)

    print("Building interaction matrix (implicit positives rating>=4.0)...")
    interactions = build_interaction_matrix(train_df, dataset)

    print("Training LightFM BPR model on ML-1M...")
    model = LightFM(loss="bpr", no_components=64)

    # Simple training schedule; you can tune epochs / learning rate if needed
    model.fit(
        interactions,
        epochs=30,
        num_threads=8,
    )

    print(f"Saving model to {MODEL_OUT} and mapping to {MAPPING_OUT}...")
    joblib.dump(model, MODEL_OUT)
    joblib.dump(dataset, MAPPING_OUT)
    print("Done.")


if __name__ == "__main__":
    main()
