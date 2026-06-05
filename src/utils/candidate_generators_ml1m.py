# # src/utils/candidate_generators_ml1m.py

# import numpy as np
# import pandas as pd
# import joblib
# import torch

# from sentence_transformers import SentenceTransformer, util
# from surprise import KNNBasic, Dataset, Reader


# # --- GLOBAL VARIABLES ---

# bpr_model_obj = None
# bpr_dataset_mapping = None
# train_df = None
# movie_embeddings = None
# sbert_model = None
# knn_model = None
# popularity_list = None

# # caching globals
# all_movie_ids = None
# all_embeddings = None


# def _load_train_df():
#     """Helper function to load ML-1M training data once."""
#     global train_df
#     if train_df is None:
#         print("Loading ML-1M training data for tools...")
#         train_df = pd.read_csv("data_ml1m/processed/train_df.csv")
#     return train_df


# def _load_bpr_components():
#     """Helper function to load the ML-1M BPR model and its dataset mapping."""
#     global bpr_model_obj, bpr_dataset_mapping
#     if bpr_model_obj is None:
#         print("Loading ML-1M BPR model...")
#         bpr_model_obj = joblib.load("artifacts/ml1m_bpr_model.pkl")
#     if bpr_dataset_mapping is None:
#         print("Loading ML-1M BPR dataset mapping...")
#         bpr_dataset_mapping = joblib.load("artifacts/ml1m_bpr_dataset_mapping.pkl")
#     return bpr_model_obj, bpr_dataset_mapping


# def _load_sbert_model_and_embeddings():
#     """Helper function to load SBERT and ML-1M embeddings once."""
#     global sbert_model, movie_embeddings, all_movie_ids, all_embeddings
#     if sbert_model is None:
#         print("Loading ML-1M SBERT model and embeddings...")
#         device = "cuda" if torch.cuda.is_available() else "cpu"
#         sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

#         movie_embeddings_data = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
#         movie_embeddings = {
#             mid: torch.tensor(emb) for mid, emb in movie_embeddings_data.items()
#         }

#         all_movie_ids = list(movie_embeddings.keys())
#         emb_list = [movie_embeddings[mid] for mid in all_movie_ids]
#         all_embeddings = torch.stack(emb_list).to(device)

#     return sbert_model, movie_embeddings, all_movie_ids, all_embeddings


# def get_precision_recommendations(user_id, n=10):
#     """Gets recommendations from the pre-trained ML-1M BPR model."""
#     model, dataset = _load_bpr_components()

#     user_map, _, item_map, _ = dataset.mapping()

#     if user_id not in user_map:
#         return get_popularity_recommendations(n)

#     user_internal_id = user_map[user_id]
#     all_item_ids_internal = list(item_map.values())

#     scores = model.predict(user_internal_id, all_item_ids_internal)

#     top_indices = np.argsort(-scores)[:n]
#     reverse_item_map = {v: k for k, v in item_map.items()}
#     recommended_movie_ids = [reverse_item_map[i] for i in top_indices]

#     return recommended_movie_ids


# def get_discovery_recommendations(user_history_ids, n=10):
#     """Gets recommendations from the SBERT model based on semantic similarity (GPU Optimized)."""
#     sbert_model, movie_embeddings, all_ids, all_embs_tensor = (
#         _load_sbert_model_and_embeddings()
#     )

#     if not user_history_ids or not any(
#         mid in movie_embeddings for mid in user_history_ids
#     ):
#         return []

#     device = all_embs_tensor.device

#     user_history_embeddings = [
#         movie_embeddings[mid].to(device)
#         for mid in user_history_ids
#         if mid in movie_embeddings
#     ]
#     if not user_history_embeddings:
#         return []

#     user_profile_embedding = torch.mean(
#         torch.stack(user_history_embeddings), dim=0
#     )

#     cosine_scores = util.cos_sim(user_profile_embedding, all_embs_tensor)[0]
#     top_results = torch.topk(cosine_scores, k=n)
#     recommended_movie_ids = [all_ids[i] for i in top_results.indices.tolist()]

#     return recommended_movie_ids


# def get_popularity_recommendations(n=10):
#     """Gets recommendations based on the most popular items in ML-1M."""
#     global popularity_list
#     if popularity_list is None:
#         print("Calculating ML-1M popularity list for the first time...")
#         train_data = _load_train_df()
#         popularity_counts = train_data["movieId"].value_counts()
#         popularity_list = popularity_counts.head(n).index.tolist()
#     return popularity_list


# def get_item_knn_recommendations(user_history_ids, n=10):
#     """Gets recommendations from a pre-trained Item-kNN model (optional, ML-1M)."""
#     global knn_model
#     train_data = _load_train_df()

#     if knn_model is None:
#         print("Training ML-1M Item-kNN model for the first time...")
#         reader = Reader(rating_scale=(0.5, 5.0))
#         data = Dataset.load_from_df(
#             train_data[["userId", "movieId", "rating"]],
#             reader,
#         )
#         trainset = data.build_full_trainset()
#         sim_options = {"name": "cosine", "user_based": False}
#         knn_model = KNNBasic(sim_options=sim_options)
#         knn_model.fit(trainset)

#     if not user_history_ids:
#         return get_popularity_recommendations(n)

#     last_item_id = user_history_ids[-1]
#     try:
#         last_item_inner_id = knn_model.trainset.to_inner_iid(last_item_id)
#         neighbor_inner_ids = knn_model.get_neighbors(last_item_inner_id, k=n)
#         recommended_movie_ids = [
#             knn_model.trainset.to_raw_iid(inner_id) for inner_id in neighbor_inner_ids
#         ]
#         return recommended_movie_ids
#     except ValueError:
#         return get_popularity_recommendations(n)


import numpy as np
import pandas as pd
import joblib
import torch

from sentence_transformers import SentenceTransformer, util
from surprise import KNNBasic, Dataset, Reader


# ══════════════════════════════════════════════════════════════════════════════
# GLOBALS (lazy-loaded, module-level cache)
# ══════════════════════════════════════════════════════════════════════════════

bpr_model_obj       = None
bpr_dataset_mapping = None
_item_ids_internal  = None   # cached once — avoids rebuilding per BPR call
_user_map           = None   # cached once — avoids mapping() per recommendation call
_item_map           = None   # cached once
_reverse_item_map   = None   # cached once — avoids dict inversion per call

train_df            = None
movie_embeddings    = None   # dict: movieId → CPU torch.Tensor (384,)
sbert_model         = None
knn_model           = None
all_movie_ids       = None
all_embeddings      = None   # GPU tensor for fast cosine search

# Full popularity ranking — cached once, sliced per call
# FIX: original cached head(n=10) at first call, so any call with n != 10
# (e.g. n=20 for BPR padding fallback) silently returned only 10 items.
_popularity_ranking = None


# ══════════════════════════════════════════════════════════════════════════════
# LOADERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_train_df():
    global train_df
    if train_df is None:
        print("Loading ML-1M training data...")
        train_df = pd.read_csv("data_ml1m/processed/train_df.csv")
    return train_df


def _load_bpr_components():
    global bpr_model_obj, bpr_dataset_mapping
    global _item_ids_internal, _user_map, _item_map, _reverse_item_map

    if bpr_model_obj is None:
        print("Loading ML-1M BPR model...")
        bpr_model_obj = joblib.load("artifacts/ml1m_bpr_model.pkl")

    if bpr_dataset_mapping is None:
        print("Loading ML-1M BPR dataset mapping...")
        bpr_dataset_mapping = joblib.load("artifacts/ml1m_bpr_dataset_mapping.pkl")

    if _item_ids_internal is None:
        mapping = bpr_dataset_mapping.mapping()
        # Handle both 2-tuple (raw Surprise) and 4-tuple (custom pkl) formats
        if len(mapping) == 4:
            _user_map, _, _item_map, _ = mapping
        elif len(mapping) == 2:
            _user_map, _item_map = mapping
        else:
            raise ValueError(
                f"Unexpected mapping() length: {len(mapping)}. "
                f"Expected 2 or 4. Check ml1m_bpr_dataset_mapping.pkl format."
            )
        # Cache all derived structures once — never call mapping() again
        _reverse_item_map  = {v: k for k, v in _item_map.items()}
        _item_ids_internal = list(_item_map.values())

    return bpr_model_obj, bpr_dataset_mapping, _item_ids_internal


def _load_sbert_model_and_embeddings():
    """
    Loads SBERT and ML-1M embeddings.

    CPU pin: movie_embeddings dict values are pinned to CPU so that
    .numpy() calls in eval scripts always work regardless of SBERT device.

    GPU matrix: all_embeddings placed on GPU for fast vectorized cosine search.
    """
    global sbert_model, movie_embeddings, all_movie_ids, all_embeddings

    if sbert_model is None:
        print("Loading ML-1M SBERT model and embeddings...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

        raw = joblib.load("artifacts/ml1m_movie_embeddings.pkl")

        # Pin to CPU — guarantees .numpy() works in eval scripts
        movie_embeddings = {
            mid: torch.tensor(emb, dtype=torch.float32, device="cpu")
            for mid, emb in raw.items()
        }

        all_movie_ids = list(movie_embeddings.keys())

        # GPU tensor for vectorized cosine search
        all_embeddings = torch.stack(
            [movie_embeddings[mid] for mid in all_movie_ids]
        ).to(device)

    return sbert_model, movie_embeddings, all_movie_ids, all_embeddings


# ══════════════════════════════════════════════════════════════════════════════
# RECOMMENDATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def get_precision_recommendations(user_id, n=10):
    """
    BPR-based precision recommendations for ML-1M.
    Falls back to popularity if user is unknown to the BPR model.

    Uses module-level cached _user_map, _item_ids_internal, _reverse_item_map —
    mapping() is never called after the first load, saving ~1000 redundant
    dict builds during a 1000-user eval.
    """
    model, _, item_ids_internal = _load_bpr_components()  # warms all caches

    if user_id not in _user_map:
        return get_popularity_recommendations(n)

    scores      = model.predict(_user_map[user_id], item_ids_internal)
    top_indices = np.argsort(-scores)[:n]

    return [_reverse_item_map[item_ids_internal[i]] for i in top_indices]


def get_discovery_recommendations(user_history_ids, n=10):
    """
    SBERT semantic similarity recommendations for ML-1M.
    Returns empty list if no history embeddings are available.
    """
    _, emb_dict, all_ids, all_embs = _load_sbert_model_and_embeddings()

    if not user_history_ids:
        return []

    device = all_embs.device

    history_embs = [
        emb_dict[mid].to(device)
        for mid in user_history_ids
        if mid in emb_dict
    ]
    if not history_embs:
        return []

    user_profile  = torch.mean(torch.stack(history_embs), dim=0)
    cosine_scores = util.cos_sim(user_profile, all_embs)[0]
    top_results   = torch.topk(cosine_scores, k=min(n, len(all_ids)))

    return [all_ids[i] for i in top_results.indices.tolist()]


def get_popularity_recommendations(n=10):
    """
    Popularity-based fallback recommendations for ML-1M.

    FIX vs original: caches the FULL popularity ranking once and slices
    per call. The original cached head(n=10) on first call, so any
    subsequent call with n != 10 silently returned only 10 items.
    """
    global _popularity_ranking
    if _popularity_ranking is None:
        print("Building ML-1M full popularity ranking...")
        train_data          = _load_train_df()
        _popularity_ranking = (
            train_data["movieId"]
            .value_counts()
            .index
            .tolist()
        )  # full catalog ranking — never truncated at cache time
    return _popularity_ranking[:n]


def get_item_knn_recommendations(user_history_ids, n=10):
    """
    Item-kNN recommendations based on last-item neighborhood.
    NOTE: Uses only the most recent item — weaker than SBERT discovery.
    Not used in the primary eval pipeline. Available for ablation only.
    """
    global knn_model
    train_data = _load_train_df()

    if knn_model is None:
        print("Training ML-1M Item-kNN model (one-time)...")
        reader   = Reader(rating_scale=(0.5, 5.0))
        data     = Dataset.load_from_df(
            train_data[["userId", "movieId", "rating"]], reader
        )
        trainset = data.build_full_trainset()
        knn_model = KNNBasic(
            sim_options={"name": "cosine", "user_based": False}
        )
        knn_model.fit(trainset)

    if not user_history_ids:
        return get_popularity_recommendations(n)

    last_item = user_history_ids[-1]
    try:
        inner_id     = knn_model.trainset.to_inner_iid(last_item)
        neighbor_ids = knn_model.get_neighbors(inner_id, k=n)
        return [knn_model.trainset.to_raw_iid(i) for i in neighbor_ids]
    except ValueError:
        return get_popularity_recommendations(n)
