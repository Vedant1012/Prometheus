# src/utils/candidate_generators_yelp.py
# Mirrors candidate_generators_amazon.py — only Yelp-specific paths changed.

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

# --- CACHING GLOBALS ---
all_item_ids = None
all_embeddings = None


def _load_train_df():
    global train_df
    if train_df is None:
        print("Loading Yelp training data for tools...")
        train_df = pd.read_csv('data/processed/yelp_train_df.csv')
    return train_df


def _load_bpr_components():
    global bpr_model_obj, bpr_dataset_mapping
    if bpr_model_obj is None:
        print("Loading Yelp BPR model...")
        bpr_model_obj = joblib.load('artifacts/yelp_bpr_model.pkl')
    if bpr_dataset_mapping is None:
        print("Loading Yelp BPR dataset mapping...")
        bpr_dataset_mapping = joblib.load('artifacts/yelp_bpr_dataset_mapping.pkl')
    return bpr_model_obj, bpr_dataset_mapping


def _load_sbert_model_and_embeddings():
    global sbert_model, item_embeddings, all_item_ids, all_embeddings

    if sbert_model is None:
        print("Loading SBERT model and Yelp embeddings...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

        item_embeddings_data = joblib.load('artifacts/yelp_item_embeddings.pkl')
        item_embeddings = {iid: torch.tensor(emb) for iid, emb in item_embeddings_data.items()}

        all_item_ids = list(item_embeddings.keys())
        emb_list = [item_embeddings[iid] for iid in all_item_ids]
        all_embeddings = torch.stack(emb_list).to(device)

    return sbert_model, item_embeddings, all_item_ids, all_embeddings


def get_precision_recommendations(user_id, n=10):
    model, dataset = _load_bpr_components()
    user_map, _, item_map, _ = dataset.mapping()

    if user_id not in user_map:
        return get_popularity_recommendations(n)

    user_internal_id = user_map[user_id]
    all_item_ids_internal = list(item_map.values())
    scores = model.predict(user_internal_id, all_item_ids_internal)
    top_indices = np.argsort(-scores)[:n]

    reverse_item_map = {v: k for k, v in item_map.items()}
    return [reverse_item_map[i] for i in top_indices]


def get_discovery_recommendations(user_history_ids, n=10):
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
    return [all_ids[i] for i in top_results.indices.tolist()]


def get_popularity_recommendations(n=10):
    global popularity_list
    if popularity_list is None:
        print("Calculating Yelp popularity list...")
        train_data = _load_train_df()
        popularity_counts = train_data['itemId'].value_counts()
        popularity_list = popularity_counts.head(n).index.tolist()
    return popularity_list


def build_candidate_pool(user_id, user_history_ids, pool_size=40):
    half = pool_size // 2
    precision_candidates = get_precision_recommendations(user_id, n=pool_size)
    discovery_candidates = get_discovery_recommendations(user_history_ids, n=half)

    seen, pool = set(), []
    for item in discovery_candidates + precision_candidates[:half]:
        if item not in seen:
            seen.add(item)
            pool.append(item)

    for item in precision_candidates[half:]:
        if len(pool) >= pool_size:
            break
        if item not in seen:
            seen.add(item)
            pool.append(item)

    return pool[:pool_size]
