# src/utils/candidate_generators.py (Optimized + Safe)

import numpy as np
import pandas as pd
import joblib
import torch
from sentence_transformers import SentenceTransformer, util
from surprise import KNNBasic, Dataset, Reader

# --- GLOBAL VARIABLES ---
bpr_model_obj = None
bpr_dataset_mapping = None
train_df = None
movie_embeddings = None
sbert_model = None
knn_model = None
popularity_list = None

# --- NEW CACHING GLOBALS (The Speed Fix) ---
all_movie_ids = None
all_embeddings = None 

def _load_train_df():
    """Helper function to load training data once."""
    global train_df
    if train_df is None:
        print("Loading training data for tools...")
        # Try/Catch block to handle different running contexts
        try:
            train_df = pd.read_csv('data/processed/train_df.csv')
        except FileNotFoundError:
            # Fallback for when running from root vs src
            train_df = pd.read_csv('artifacts/train_df.csv')
    return train_df

def _load_bpr_components():
    """Helper function to load the BPR model and its dataset mapping."""
    global bpr_model_obj, bpr_dataset_mapping
    if bpr_model_obj is None:
        print("Loading BPR model...")
        bpr_model_obj = joblib.load('artifacts/bpr_model.pkl')
    if bpr_dataset_mapping is None:
        print("Loading BPR dataset mapping...")
        bpr_dataset_mapping = joblib.load('artifacts/bpr_dataset_mapping.pkl')
    return bpr_model_obj, bpr_dataset_mapping

def _load_sbert_model_and_embeddings():
    """Helper function to load SBERT and embeddings once."""
    global sbert_model, movie_embeddings, all_movie_ids, all_embeddings
    
    if sbert_model is None:
        print("Loading SBERT model and embeddings...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        
        movie_embeddings_data = joblib.load('artifacts/movie_embeddings.pkl')
        movie_embeddings = {mid: torch.tensor(emb) for mid, emb in movie_embeddings_data.items()}
        
        # --- OPTIMIZATION START ---
        # Pre-compute the stack ONCE and move to GPU
        all_movie_ids = list(movie_embeddings.keys())
        # Stack into (N, Dim) tensor
        emb_list = [movie_embeddings[mid] for mid in all_movie_ids]
        all_embeddings = torch.stack(emb_list).to(device)
        # --- OPTIMIZATION END ---
        
    return sbert_model, movie_embeddings, all_movie_ids, all_embeddings

def get_precision_recommendations(user_id, n=10):
    """Gets recommendations from the pre-trained BPR model."""
    model, dataset = _load_bpr_components()
    
    # Get the internal integer IDs for the user and all items from the dataset mapping
    user_map, _, item_map, _ = dataset.mapping()
    
    if user_id not in user_map:
        # Fallback to popularity if user is unknown to the BPR model
        return get_popularity_recommendations(n)

    user_internal_id = user_map[user_id]
    all_item_ids_internal = list(item_map.values())
    
    # Predict scores for the user against all items
    # (Note: This assumes your BPR object supports batch predict, matching your original code)
    scores = model.predict(user_internal_id, all_item_ids_internal)
    
    # Get the top N item indices
    top_indices = np.argsort(-scores)[:n]
    
    # Map internal indices back to original movieIds
    reverse_item_map = {v: k for k, v in item_map.items()}
    recommended_movie_ids = [reverse_item_map[i] for i in top_indices]
    
    return recommended_movie_ids

def get_discovery_recommendations(user_history_ids, n=10):
    """Gets recommendations from the SBERT model based on semantic similarity (GPU Optimized)."""
    # Unpack the pre-computed resources
    sbert_model, movie_embeddings, all_ids, all_embs_tensor = _load_sbert_model_and_embeddings()
    
    if not user_history_ids or not any(mid in movie_embeddings for mid in user_history_ids):
        return [] 
    
    device = all_embs_tensor.device
    
    # Build user profile from history
    # Only pick items that exist in our embeddings
    user_history_embeddings = [movie_embeddings[mid].to(device) for mid in user_history_ids if mid in movie_embeddings]
    
    if not user_history_embeddings:
        return []

    # Mean embedding (Profile)
    user_profile_embedding = torch.mean(torch.stack(user_history_embeddings), dim=0)
    
    # Calculate Cosine Similarity against the PRE-COMPUTED tensor
    # util.cos_sim handles normalization efficiently on GPU
    cosine_scores = util.cos_sim(user_profile_embedding, all_embs_tensor)[0]
    
    # Get Top K
    top_results = torch.topk(cosine_scores, k=n)
    
    # Map indices back to MovieIDs using the cached list
    recommended_movie_ids = [all_ids[i] for i in top_results.indices.tolist()]
    
    return recommended_movie_ids

def get_popularity_recommendations(n=10):
    """Gets recommendations based on the most popular items."""
    global popularity_list
    if popularity_list is None:
        print("Calculating popularity list for the first time...")
        train_data = _load_train_df()
        popularity_counts = train_data['movieId'].value_counts()
        popularity_list = popularity_counts.head(n).index.tolist()
    return popularity_list

def get_item_knn_recommendations(user_history_ids, n=10):
    """Gets recommendations from a pre-trained Item-kNN model."""
    global knn_model
    train_data = _load_train_df()
    if knn_model is None:
        print("Training Item-kNN model for the first time...")
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(train_data[['userId', 'movieId', 'rating']], reader)
        trainset = data.build_full_trainset()
        sim_options = {'name': 'cosine', 'user_based': False}
        knn_model = KNNBasic(sim_options=sim_options)
        knn_model.fit(trainset)
    if not user_history_ids:
        return get_popularity_recommendations(n)
    last_item_id = user_history_ids[-1]
    try:
        last_item_inner_id = knn_model.trainset.to_inner_iid(last_item_id)
        neighbor_inner_ids = knn_model.get_neighbors(last_item_inner_id, k=n)
        recommended_movie_ids = [knn_model.trainset.to_raw_iid(inner_id) for inner_id in neighbor_inner_ids]
        return recommended_movie_ids
    except ValueError:
        return get_popularity_recommendations(n)
