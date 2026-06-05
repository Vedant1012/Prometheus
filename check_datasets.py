import os
import sys

sys.path.insert(0, os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment
from src.environments.slate_env_ml1m import SlateRecSimEnvironmentML1M
import joblib

def check_datasets():
    print("Loading ML-1M...")
    env_1m = SlateRecSimEnvironmentML1M()
    valid_users_1m = len(env_1m.valid_user_ids)
    emb_1m = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
    items_1m = len(emb_1m)
    
    print(f"ML-1M: {valid_users_1m} valid users, {items_1m} embedded items")
    
    print("Loading ML-25M...")
    env_25m = SlateRecSimEnvironment()
    valid_users_25m = len(env_25m.valid_user_ids)
    emb_25m = joblib.load("artifacts/movie_embeddings.pkl")
    items_25m = len(emb_25m)
    
    print(f"ML-25M: {valid_users_25m} valid users, {items_25m} embedded items")

if __name__ == "__main__":
    check_datasets()
