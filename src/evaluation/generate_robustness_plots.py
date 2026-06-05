import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm

# If you need sentence_transformers.util elsewhere you can re-add it
# from sentence_transformers import util

# --- PROJECT PATH SETUP ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings
)
from train_composition_agent import state_to_vector


# ======================
# CONFIG
# ======================
NUM_TEST_USERS = 100          # for t-SNE sampling and MMR user loop
SLATE_SIZE = 10
NUM_CANDIDATES = 40
STATE_SIZE = 389
EMBEDDING_DIM = 384
HIDDEN_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths to trained agents
BC_PATH = 'artifacts/models_act2/bc_baseline_agent.pth'
KRONOS_PATH = 'artifacts/models_act3_kronos/generator_kronos_episode_20000.pth'

# Output directory
OUT_DIR = "artifacts/results"
os.makedirs(OUT_DIR, exist_ok=True)

# ======================
# FINAL MOVIELENS-25M METRICS (from paper table)
# ======================
# Relevance = cosine relevance, ILD = intra-list diversity
METRICS_25M = {
    "BC Baseline": {
        "Rel": 0.8197,
        "ILD": 0.2586,
    },
    "GAIL": {
        "Rel": 0.8173,
        "ILD": 0.2625,
    },
    "Composition Agent": {
        "Rel": 0.8254,
        "ILD": 0.2275,
    },
    "MMR Oracle (α=0.5)": {
        "Rel": 0.7732,
        "ILD": 0.3996,
    },
    "Pure AIRL (λ=0)": {
        "Rel": 0.7641,
        "ILD": 0.3812,
    },
    "Kronos (λ=0.5)": {
        "Rel": 0.7667,
        "ILD": 0.3631,
    },
    # If you later want Naive RL or MMR α=0.3/0.7, add them here.
}


# ======================
# 1. HELPER: SLATE EMBEDDINGS FOR T-SNE
# ======================
def get_slate_embeddings(agent, env, sbert_map, test_users):
    """
    Generate one slate per user and return their mean SBERT embedding
    for visualization.
    """
    agent.eval()
    slate_vectors = []

    for uid in tqdm(test_users, desc="Generating slates"):
        # User history
        user_hist = env.train_df[env.train_df['userId'] == uid]['movieId'].tolist()
        if len(user_hist) == 0:
            continue

        # Build UserState and state vector
        state_obj = UserState(user_id=uid)
        state_obj.rating_count = len(user_hist)
        state_obj.recent_history_ids = (
            user_hist[-5:] if len(user_hist) > 5 else user_hist
        )
        state_vec = state_to_vector(state_obj, env)

        # Candidate pool
        prec = get_precision_recommendations(uid, n=20)
        disc = get_discovery_recommendations(user_hist, n=20)
        pool = prec + disc
        if len(pool) < NUM_CANDIDATES:
            pool.extend(prec[: NUM_CANDIDATES - len(pool)])

        # Map to SBERT embeddings
        cand_embs = [sbert_map[mid] for mid in pool if mid in sbert_map]
        if len(cand_embs) < SLATE_SIZE:
            continue

        cand_tensor = torch.stack(cand_embs).unsqueeze(0).to(DEVICE)  # (1, N, 384)
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action_indices, _ = agent.choose_actions(state_tensor, cand_tensor)

        # Mean embedding over chosen items
        chosen_indices = action_indices[0].cpu().numpy()
        chosen_embs = cand_tensor[0][chosen_indices]  # (K, 384)
        slate_mean_emb = torch.mean(chosen_embs, dim=0).cpu().numpy()
        slate_vectors.append(slate_mean_emb)

    if len(slate_vectors) == 0:
        return np.zeros((0, EMBEDDING_DIM))

    return np.array(slate_vectors)


# ======================
# MAIN
# ======================
if __name__ == "__main__":
    # --- ENV + SBERT ---
    print("Loading environment and embeddings...")
    env = SlateRecSimEnvironment()
    _, sbert_map_cpu, _, _ = _load_sbert_model_and_embeddings()
    sbert_map_gpu = {k: v.to(DEVICE) for k, v in sbert_map_cpu.items()}
    all_users = env.train_df['userId'].unique()
    test_users = all_users[:NUM_TEST_USERS]

    # ======================
    # PART 1: T-SNE VISUALIZATION (BC vs Kronos)
    # ======================
    print("\n=== Part 1: t-SNE Visualization ===")

    # Load agents
    bc_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    bc_agent.load_state_dict(torch.load(BC_PATH, map_location=DEVICE))

    kronos_agent = SlateGenerator(STATE_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CANDIDATES).to(DEVICE)
    kronos_agent.load_state_dict(torch.load(KRONOS_PATH, map_location=DEVICE))

    # Collect slate embeddings
    print("Collecting BC slate embeddings...")
    bc_vecs = get_slate_embeddings(bc_agent, env, sbert_map_gpu, test_users)

    print("Collecting Kronos slate embeddings...")
    kronos_vecs = get_slate_embeddings(kronos_agent, env, sbert_map_gpu, test_users)

    # Subsample to equal counts for a fair visualization
    n_bc = len(bc_vecs)
    n_kronos = len(kronos_vecs)
    if n_bc == 0 or n_kronos == 0:
        raise RuntimeError("No slate embeddings collected for BC or Kronos.")

    min_n = min(n_bc, n_kronos)
    bc_sub = bc_vecs[:min_n]
    kronos_sub = kronos_vecs[:min_n]

    combined = np.vstack([bc_sub, kronos_sub])
    labels = (["BC Baseline"] * len(bc_sub)) + (["Kronos (Ours)"] * len(kronos_sub))

    # t-SNE configuration
    perplexity = min(30, max(5, combined.shape[0] // 3))
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    )
    print("Running t-SNE...")
    embedded = tsne.fit_transform(combined)

    # Plot t-SNE
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=embedded[:, 0],
        y=embedded[:, 1],
        hue=labels,
        style=labels,
        s=60,
        palette=['#1f77b4', '#d62728'],
        alpha=0.8,
        edgecolor='none'
    )
    plt.title("Latent Space Visualization of Generated Slates (t-SNE)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    tsne_path = os.path.join(OUT_DIR, "figure_tsne.png")
    plt.tight_layout()
    plt.savefig(tsne_path, dpi=300)
    plt.close()
    print(f"✅ T-SNE plot saved to {tsne_path}")

    # ======================
    # PART 2: RELEVANCE–DIVERSITY PARETO FRONTIER
    # ======================
    print("\n=== Part 2: Relevance–Diversity Frontier ===")

    # Define which points form the "rigidity frontier" (MMR + Pure AIRL)
    rigidity_keys = ["Pure AIRL (λ=0)", "MMR Oracle (α=0.5)"]
    rigidity_points = np.array(
        [[METRICS_25M[k]["ILD"], METRICS_25M[k]["Rel"]] for k in rigidity_keys]
    )
    rigidity_points = rigidity_points[np.argsort(rigidity_points[:, 0])]  # sort by ILD

    plt.figure(figsize=(10, 6))

    # Plot rigidity frontier
    plt.plot(
        rigidity_points[:, 0],
        rigidity_points[:, 1],
        linestyle='--',
        color='gray',
        label='Rigidity Frontier (MMR + Pure AIRL)'
    )

    # Scatter all methods from the table
    for name, vals in METRICS_25M.items():
        x = vals["ILD"]
        y = vals["Rel"]

        if name == "BC Baseline":
            plt.scatter(x, y, color='#1f77b4', s=150, marker='o', label='BC Baseline')
        elif "Kronos" in name:
            plt.scatter(x, y, color='#d62728', s=200, marker='*', label='Kronos (λ=0.5)')
        elif "MMR" in name or "Pure AIRL" in name:
            plt.scatter(x, y, color='gray', s=80, marker='x', alpha=0.9)
        else:
            # GAIL, Composition: light gray points
            plt.scatter(x, y, color='lightgray', s=60, alpha=0.8)

    plt.xlabel('Intra-List Diversity (Higher is Better)')
    plt.ylabel('Semantic Relevance (Higher is Better)')
    plt.title('Relevance–Diversity Trade-off Frontier (MovieLens-25M)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    pareto_path = os.path.join(OUT_DIR, "figure_pareto.png")
    plt.tight_layout()
    plt.savefig(pareto_path, dpi=300)
    plt.close()
    print(f"✅ Pareto plot saved to {pareto_path}")

    # ======================
    # PART 3: BAR CHART (BC vs Kronos)
    # ======================
    print("\n=== Part 3: BC vs Kronos Bar Chart ===")

    bc_rel = METRICS_25M["BC Baseline"]["Rel"]
    bc_ild = METRICS_25M["BC Baseline"]["ILD"]
    kronos_rel = METRICS_25M["Kronos (λ=0.5)"]["Rel"]
    kronos_ild = METRICS_25M["Kronos (λ=0.5)"]["ILD"]

    models = ['BC Baseline', 'Kronos']
    relevance = [bc_rel, kronos_rel]
    diversity = [bc_ild, kronos_ild]

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(8, 6))
    plt.bar(x - width / 2, relevance, width, label='Relevance', color='#1f77b4')
    plt.bar(x + width / 2, diversity, width, label='Diversity', color='#2ca02c')

    # Add numeric labels on top of bars
    for i, (r, d) in enumerate(zip(relevance, diversity)):
        plt.text(x[i] - width / 2, r + 0.005, f"{r:.2f}", ha='center', va='bottom', fontsize=9)
        plt.text(x[i] + width / 2, d + 0.005, f"{d:.2f}", ha='center', va='bottom', fontsize=9)

    plt.ylabel('Score')
    plt.xticks(x, models)
    plt.ylim(0.0, 0.9)
    plt.title('Performance Comparison: BC vs Kronos (MovieLens-25M)')
    plt.legend()
    plt.tight_layout()
    bar_path = os.path.join(OUT_DIR, "results_chart.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"✅ Bar chart saved to {bar_path}")

    print("\nAll figures regenerated.")
