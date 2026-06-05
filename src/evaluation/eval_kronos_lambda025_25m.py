# eval_kronos_lambda025_25m.py

import torch
import sys
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

# Make project modules importable (same as final_comprehensive_eval.py)
sys.path.append(os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)

# --- CONFIG ---

NUM_TEST_USERS = 1000
NUM_CANDIDATES = 40
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_NAME = "Kronos (λ=0.25, 25M)"
MODEL_PATH = "artifacts/models_act3_kronos_lambda025/generator_kronos_lambda025_episode_20000.pth"
OUTPUT_CSV = "artifacts/results/kronos_lambda025_25m_metrics.csv"


def calculate_ild(slate_embeddings):
    """Intra-List Diversity: 1 - mean cosine similarity."""
    if len(slate_embeddings) < 2:
        return 0.0
    sim_matrix = cosine_similarity(slate_embeddings)
    upper_tri = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
    return 1.0 - np.mean(upper_tri)


def run_eval():
    print(f"Evaluating {MODEL_NAME} on MovieLens-25M")
    print(f"Loading Environment & SBERT...")

    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

    # Users to evaluate
    test_users = env.train_df["userId"].unique()[:NUM_TEST_USERS]
    catalog_size = len(env.train_df["movieId"].unique())
    print(f"Catalog Size: {catalog_size}")
    print(f"Num eval users: {len(test_users)}")

    # Held-out positives (ratings >= 4)
    test_df = env.test_df
    pos_df = test_df[test_df["rating"] >= 4.0]
    user_to_positives = (
        pos_df.groupby("userId")["movieId"]
        .apply(lambda x: set(x.tolist()))
        .to_dict()
    )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATH}")

    # Load Kronos λ=0.25 generator
    agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    agent.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    agent.eval()

    total_rel = []
    total_div = []
    total_hit10 = []
    unique_items = set()

    for uid in tqdm(test_users, desc=f"Evaluating {MODEL_NAME}"):
        # 1. Build user profile from training history
        user_hist = env.train_df[env.train_df["userId"] == uid]["movieId"].tolist()
        hist_embs = [sbert_map[m] for m in user_hist if m in sbert_map]
        if not hist_embs:
            continue
        user_profile = np.mean([e.numpy() for e in hist_embs], axis=0).reshape(1, -1)

        # 2. Build candidate pool (20 precision + 20 discovery, pad if needed)
        prec = get_precision_recommendations(uid, n=20)
        disc = get_discovery_recommendations(user_hist, n=20)
        pool = prec + disc
        if len(pool) < NUM_CANDIDATES:
            pool.extend(prec[: NUM_CANDIDATES - len(pool)])
        raw_pool = pool[:NUM_CANDIDATES]

        # 3. Align embeddings
        valid_pool = []
        cand_embs_list = []
        for mid in raw_pool:
            if mid in sbert_map:
                cand_embs_list.append(sbert_map[mid].numpy())
                valid_pool.append(mid)
        if not valid_pool:
            continue

        cand_embs_np = np.array(cand_embs_list)

        # 4. Build user state and run agent
        state_obj = UserState(user_id=uid)
        state_obj.rating_count = len(user_hist)
        state_obj.recent_history_ids = (
            user_hist[-5:] if len(user_hist) > 5 else user_hist
        )
        state_vec = state_to_vector(state_obj, env)

        cand_tensor = torch.tensor(cand_embs_np).unsqueeze(0).to(DEVICE)
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
        indices = action_indices[0].cpu().numpy()

        final_ids = []
        final_embs = []
        for idx in indices:
            if idx < len(valid_pool):
                final_ids.append(valid_pool[idx])
                final_embs.append(cand_embs_np[idx])

        # 5. Metrics
        if final_embs:
            slate_matrix = np.array(final_embs)
            # Relevance: mean similarity to user profile
            rel = np.mean(cosine_similarity(slate_matrix, user_profile))
            # Diversity: ILD
            div = calculate_ild(slate_matrix)
            total_rel.append(rel)
            total_div.append(div)
            unique_items.update(final_ids)

            # Hit@10: does slate intersect held-out positives?
            positives = user_to_positives.get(uid, set())
            hit = 1.0 if any(mid in positives for mid in final_ids) else 0.0
            total_hit10.append(hit)

    if not total_rel:
        print("No valid users with embeddings; results are empty.")
        metrics = {
            "Model": MODEL_NAME,
            "Relevance": 0.0,
            "Diversity": 0.0,
            "Hit@10": 0.0,
            "Coverage (%)": 0.0,
            "Unique Items": 0,
        }
    else:
        metrics = {
            "Model": MODEL_NAME,
            "Relevance": float(np.mean(total_rel)),
            "Diversity": float(np.mean(total_div)),
            "Hit@10": float(np.mean(total_hit10)),
            "Coverage (%)": float(len(unique_items) / catalog_size * 100.0),
            "Unique Items": int(len(unique_items)),
        }

    # Print results
    print("\n" + "=" * 60)
    print(f"RESULTS: {MODEL_NAME} (MovieLens-25M)")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:>12}: {v:.4f}")
        else:
            print(f"{k:>12}: {v}")
    print("=" * 60)

    # Save to CSV (append or create)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df = pd.DataFrame([metrics])
    write_header = not os.path.exists(OUTPUT_CSV)
    df.to_csv(OUTPUT_CSV, mode="a", index=False, header=write_header)
    print(f"Saved metrics to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_eval()
