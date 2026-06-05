# Mirrors candidate_generators.py exactly — only Amazon-specific paths and column names changed.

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
item_embeddings = None
sbert_model = None
knn_model = None
popularity_list = None

# --- CACHING GLOBALS (Speed Fix) ---
all_item_ids = None
all_embeddings = None


def _load_train_df():
    """Helper function to load Amazon training data once."""
    global train_df
    if train_df is None:
        print("Loading Amazon training data for tools...")
        try:
            train_df = pd.read_csv('data/processed/amazon_train_df.csv')
        except FileNotFoundError:
            train_df = pd.read_csv('artifacts/amazon_train_df.csv')
    return train_df


def _load_bpr_components():
    """Helper function to load the Amazon BPR model and its dataset mapping."""
    global bpr_model_obj, bpr_dataset_mapping
    if bpr_model_obj is None:
        print("Loading Amazon BPR model...")
        bpr_model_obj = joblib.load('artifacts/amazon_bpr_model.pkl')
    if bpr_dataset_mapping is None:
        print("Loading Amazon BPR dataset mapping...")
        bpr_dataset_mapping = joblib.load('artifacts/amazon_bpr_dataset_mapping.pkl')
    return bpr_model_obj, bpr_dataset_mapping


def _load_sbert_model_and_embeddings():
    """Helper function to load SBERT and Amazon item embeddings once."""
    global sbert_model, item_embeddings, all_item_ids, all_embeddings

    if sbert_model is None:
        print("Loading SBERT model and Amazon embeddings...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

        item_embeddings_data = joblib.load('artifacts/amazon_item_embeddings.pkl')
        item_embeddings = {iid: torch.tensor(emb) for iid, emb in item_embeddings_data.items()}

        # Pre-compute the full stack ONCE and move to device
        all_item_ids = list(item_embeddings.keys())
        emb_list = [item_embeddings[iid] for iid in all_item_ids]
        all_embeddings = torch.stack(emb_list).to(device)

    return sbert_model, item_embeddings, all_item_ids, all_embeddings


def get_precision_recommendations(user_id, n=10):
    """Gets recommendations from the pre-trained Amazon BPR model."""
    model, dataset = _load_bpr_components()

    user_map, _, item_map, _ = dataset.mapping()

    if user_id not in user_map:
        return get_popularity_recommendations(n)

    user_internal_id = user_map[user_id]
    all_item_ids_internal = list(item_map.values())

    scores = model.predict(user_internal_id, all_item_ids_internal)
    top_indices = np.argsort(-scores)[:n]

    reverse_item_map = {v: k for k, v in item_map.items()}
    recommended_item_ids = [reverse_item_map[i] for i in top_indices]

    return recommended_item_ids


def get_discovery_recommendations(user_history_ids, n=10):
    """Gets recommendations from SBERT based on semantic similarity (GPU Optimized)."""
    sbert_model, item_embs, all_ids, all_embs_tensor = _load_sbert_model_and_embeddings()

    if not user_history_ids or not any(iid in item_embs for iid in user_history_ids):
        return []

    device = all_embs_tensor.device

    user_history_embeddings = [item_embs[iid].to(device) for iid in user_history_ids if iid in item_embs]

    if not user_history_embeddings:
        return []

    user_profile_embedding = torch.mean(torch.stack(user_history_embeddings), dim=0)
    cosine_scores = util.cos_sim(user_profile_embedding, all_embs_tensor)[0]

    top_results = torch.topk(cosine_scores, k=n)
    recommended_item_ids = [all_ids[i] for i in top_results.indices.tolist()]

    return recommended_item_ids


def get_popularity_recommendations(n=10):
    """Gets recommendations based on the most popular Amazon items."""
    global popularity_list
    if popularity_list is None:
        print("Calculating Amazon popularity list for the first time...")
        train_data = _load_train_df()
        popularity_counts = train_data['itemId'].value_counts()
        popularity_list = popularity_counts.head(n).index.tolist()
    return popularity_list


def get_item_knn_recommendations(user_history_ids, n=10):
    """Gets recommendations from a pre-trained Item-kNN model on Amazon data."""
    global knn_model
    train_data = _load_train_df()
    if knn_model is None:
        print("Training Amazon Item-kNN model for the first time...")
        reader = Reader(rating_scale=(1.0, 5.0))
        data = Dataset.load_from_df(train_data[['userId', 'itemId', 'rating']], reader)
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
        recommended_item_ids = [knn_model.trainset.to_raw_iid(inner_id) for inner_id in neighbor_inner_ids]
        return recommended_item_ids
    except ValueError:
        return get_popularity_recommendations(n)


def build_candidate_pool(user_id, user_history_ids, pool_size=40):
    """
    Constructs the 40-item hybrid candidate pool per the paper (Section 3.2):
      1. BPR top-20  (precision)
      2. SBERT top-20 (discovery / semantic)
      3. Combine, deduplicate, pad with BPR ranks 21-40 if needed.
    """
    half = pool_size // 2  # 20

    # Fetch full BPR ranking (top-40) so we can pad later
    precision_candidates = get_precision_recommendations(user_id, n=pool_size)

    # Fetch SBERT top-20
    discovery_candidates = get_discovery_recommendations(user_history_ids, n=half)

    # Merge: SBERT first, then BPR top-20, deduped
    seen = set()
    pool = []
    for item in discovery_candidates + precision_candidates[:half]:
        if item not in seen:
            seen.add(item)
            pool.append(item)

    # Pad with BPR ranks 21-40 until we have exactly pool_size items
    for item in precision_candidates[half:]:
        if len(pool) >= pool_size:
            break
        if item not in seen:
            seen.add(item)
            pool.append(item)

    return pool[:pool_size]