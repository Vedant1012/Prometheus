import torch
import numpy as np
from tqdm import tqdm
from src.environments.slate_env import SlateRecSimEnvironment, UserState
from src.imitation_learning.generator import SlateGenerator
from src.utils.candidate_generators import (
    get_precision_recommendations,
    get_discovery_recommendations,
    _load_sbert_model_and_embeddings,
)
from train_composition_agent import state_to_vector
from sklearn.metrics.pairwise import cosine_similarity

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
env = SlateRecSimEnvironment()
_, sbert_map, _, _ = _load_sbert_model_and_embeddings()

rng = np.random.default_rng(42)
test_users = rng.choice(env.valid_user_ids, size=1000, replace=False).tolist()
pos_df = env.test_df[env.test_df['rating'] >= 4.0]
user_pos = pos_df.groupby('userId')['movieId'].apply(lambda x: set(x)).to_dict()
zero_vec = np.zeros(384, dtype=np.float32)

def compute_ild(embs):
    if len(embs) < 2:
        return 0.0
    sim = cosine_similarity(embs)
    upper = sim[np.triu_indices(len(sim), k=1)]
    return float(1.0 - np.mean(upper))

print('Full 1000-user sweep: V2 episodes 3000, 4000, 5000')
print('=' * 60)

for ep in [3000, 4000, 5000]:
    path = f'artifacts/models_act3_kronos_v2/generator_kronos_episode_{ep}.pth'
    agent = SlateGenerator(389, 384, 256, 40).to(device)
    agent.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    agent.eval()

    hits, ilds = [], []

    for uid in tqdm(test_users, desc=f'Episode {ep}'):
        ud = env.train_df[env.train_df['userId'] == uid].sort_values('timestamp')
        uh = ud['movieId'].tolist()
        if not uh:
            continue

        bpr = get_precision_recommendations(uid, n=120) or []
        sc  = get_discovery_recommendations(uh[-5:], n=20) or []
        seen, pool = set(), []
        for mid in bpr[:20] + sc + bpr[20:]:
            if mid not in seen:
                seen.add(mid)
                pool.append(mid)
            if len(pool) == 40:
                break
        while len(pool) < 40 and pool:
            pool.append(pool[0])
        if not pool:
            continue

        ce = torch.FloatTensor(np.array([
            sbert_map[m].numpy() if m in sbert_map else zero_vec
            for m in pool
        ])).unsqueeze(0).to(device)

        so = UserState(user_id=uid)
        so.rating_count       = len(uh)
        so.avg_rating         = float(ud['rating'].mean())
        so.session_length     = 0
        so.time_since_last    = 0.0
        so.genre_diversity    = 0.0
        so.recent_history_ids = uh[-5:]

        st = torch.FloatTensor(state_to_vector(so, env)).unsqueeze(0).to(device)
        with torch.no_grad():
            ai, _ = agent.choose_actions(st, ce, deterministic=True)

        indices    = ai[0].cpu().numpy()
        slate_ids  = [pool[i] for i in indices]
        slate_embs = np.array([
            sbert_map[m].numpy() if m in sbert_map else zero_vec
            for m in slate_ids
        ])

        pos = user_pos.get(uid, set())
        hits.append(1.0 if any(m in pos for m in slate_ids) else 0.0)
        ilds.append(compute_ild(slate_embs))

    se = np.sqrt(np.mean(hits) * (1 - np.mean(hits)) / len(hits))
    print(f"Episode {ep:>5} | Hit@10 = {np.mean(hits):.4f} +/- {se:.4f} | ILD = {np.mean(ilds):.4f} | N = {len(hits)}")

print('=' * 60)
