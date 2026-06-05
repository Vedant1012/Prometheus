import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

import torch
import sys

# Make sure we can import your project modules
sys.path.append(os.getcwd())

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from train_composition_agent import state_to_vector
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)

# --- CONFIG (match final_comprehensive_eval) ---

NUM_TEST_USERS = 1000
NUM_CANDIDATES = 40
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATHS = {
    "BC Baseline": "artifacts/models_act2/bc_baseline_agent.pth",
    "Kronos (Ours)": "artifacts/models_act3_kronos/generator_kronos_episode_20000.pth",
    "Pure AIRL (Lambda=0)": "artifacts/models_ablation_lambda0/generator_kronos_episode_10000.pth",
}

def build_head_tail(env, head_frac=0.10):
    """Compute head/tail sets from training popularity."""
    pop = env.train_df.groupby("movieId").size().sort_values(ascending=False)
    n_items = len(pop)
    head_cut = int(head_frac * n_items)
    head_ids = set(pop.index[:head_cut])
    tail_ids = set(pop.index[head_cut:])
    print(f"Total items: {n_items}, head size: {len(head_ids)}, tail size: {len(tail_ids)}")
    return head_ids, tail_ids

def mmr_rerank(cand_embs, cand_ids, user_profile, lambda_val=0.5, k=10):
    selected_indices = []
    candidate_indices = list(range(len(cand_ids)))
    sims_to_user = cosine_similarity(cand_embs, user_profile).flatten()

    for _ in range(min(k, len(cand_ids))):
        best_score = -float("inf")
        best_idx = -1
        for i in candidate_indices:
            if i in selected_indices:
                continue
            rel = sims_to_user[i]
            if not selected_indices:
                div = 0.0
            else:
                curr_emb = cand_embs[i].reshape(1, -1)
                sel_embs = cand_embs[selected_indices]
                div = np.max(cosine_similarity(curr_emb, sel_embs))
            score = lambda_val * rel - (1.0 - lambda_val) * div
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx != -1:
            selected_indices.append(best_idx)
    return [cand_ids[i] for i in selected_indices]

def compute_head_tail_for_model(name, agent, env, sbert_map, head_ids, tail_ids, use_mmr=False):
    # Use same user set as your main eval
    test_users = env.train_df["userId"].unique()[:NUM_TEST_USERS]

    total_head = 0
    total_tail = 0
    total_items = 0

    for uid in tqdm(test_users, desc=f"Head/Tail for {name}"):
        # Build user history and profile
        user_hist = env.train_df[env.train_df["userId"] == uid]["movieId"].tolist()
        hist_embs = [sbert_map[m] for m in user_hist if m in sbert_map]
        if not hist_embs:
            continue
        user_profile = np.mean([e.numpy() for e in hist_embs], axis=0).reshape(1, -1)

        # Build candidate pool
        prec = get_precision_recommendations(uid, n=20)
        disc = get_discovery_recommendations(user_hist, n=20)
        pool = prec + disc
        if len(pool) < NUM_CANDIDATES:
            pool.extend(prec[:NUM_CANDIDATES - len(pool)])
        raw_pool = pool[:NUM_CANDIDATES]

        valid_pool = []
        cand_embs_list = []
        for mid in raw_pool:
            if mid in sbert_map:
                cand_embs_list.append(sbert_map[mid].numpy())
                valid_pool.append(mid)
        if not valid_pool:
            continue
        cand_embs_np = np.array(cand_embs_list)

        # Select slate
        if use_mmr:
            final_ids = mmr_rerank(cand_embs_np, valid_pool, user_profile, lambda_val=0.5, k=10)
        else:
            state_obj = UserState(user_id=uid)
            state_obj.rating_count = len(user_hist)
            state_obj.recent_history_ids = user_hist[-5:] if len(user_hist) > 5 else user_hist
            state_vec = state_to_vector(state_obj, env)
            cand_tensor = torch.tensor(cand_embs_np).unsqueeze(0).to(DEVICE)
            state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)
            indices = action_indices[0].cpu().numpy()
            final_ids = []
            for idx in indices:
                if idx < len(valid_pool):
                    final_ids.append(valid_pool[idx])

        # Head/tail counts
        for mid in final_ids:
            total_items += 1
            if mid in head_ids:
                total_head += 1
            elif mid in tail_ids:
                total_tail += 1

    if total_items == 0:
        return np.nan, np.nan

    head_frac = total_head / total_items
    tail_frac = total_tail / total_items
    return head_frac, tail_frac

def main():
    print("Loading environment and SBERT...")
    env = SlateRecSimEnvironment()
    _, sbert_map, _, _ = _load_sbert_model_and_embeddings()

    head_ids, tail_ids = build_head_tail(env, head_frac=0.10)

    results = []

    # BC, Kronos, Pure AIRL
    for name, path in PATHS.items():
        if not os.path.exists(path):
            print(f"Skipping {name} (model not found at {path})")
            continue
        agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
        agent.load_state_dict(torch.load(path, map_location=DEVICE))
        agent.eval()

        head_frac, tail_frac = compute_head_tail_for_model(
            name, agent, env, sbert_map, head_ids, tail_ids, use_mmr=False
        )
        results.append({"model": name, "head_frac": head_frac, "tail_frac": tail_frac})

    # MMR oracle
    mmr_head, mmr_tail = compute_head_tail_for_model(
        "MMR Oracle (Lambda=0.5)", agent=None, env=env, sbert_map=sbert_map,
        head_ids=head_ids, tail_ids=tail_ids, use_mmr=True
    )
    results.append({"model": "MMR Oracle (Lambda=0.5)", "head_frac": mmr_head, "tail_frac": mmr_tail})

    df = pd.DataFrame(results)
    print("\nHead/Tail exposure on MovieLens-25M (top-10% head):")
    print(df.to_string(index=False, float_format="%.3f"))

if __name__ == "__main__":
    main()
