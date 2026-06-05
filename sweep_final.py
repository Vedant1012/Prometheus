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


def evaluate_checkpoint(episode):
    path = f'artifacts/models_act3_kronos/generator_kronos_episode_{episode}.pth'
    agent = SlateGenerator(389, 384, 256, 40).to(device)
    agent.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    agent.eval()

    hits, ilds = [], []

    for uid in tqdm(test_users, desc=f'Episode {episode}'):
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

        indices   = ai[0].cpu().numpy()
        slate_ids = [pool[i] for i in indices]
        slate_embs = np.array([
            sbert_map[m].numpy() if m in sbert_map else zero_vec
            for m in slate_ids
        ])

        pos = user_pos.get(uid, set())
        hits.append(1.0 if any(m in pos for m in slate_ids) else 0.0)
        ilds.append(compute_ild(slate_embs))

    se = np.sqrt(np.mean(hits) * (1 - np.mean(hits)) / len(hits))
    return {
        'episode': episode,
        'hit10':   np.mean(hits),
        'ild':     np.mean(ilds),
        'se':      se,
        'n':       len(hits),
    }


print('Full 1000-user sweep: Episode 4000 vs 12000')
print('=' * 60)

results = [evaluate_checkpoint(ep) for ep in [4000, 12000]]

for r in results:
    print(f"Episode {r['episode']:>6} | Hit@10 = {r['hit10']:.4f} +/- {r['se']:.4f} | ILD = {r['ild']:.4f} | N = {r['n']}")

print('=' * 60)
r0, r1 = results[0], results[1]
margin = 0.005

if r0['hit10'] > r1['hit10'] + margin:
    print(f"RECOMMENDATION: Use Episode 4000 (Hit@10 {r0['hit10']:.4f} > {r1['hit10']:.4f})")
elif r1['hit10'] > r0['hit10'] + margin:
    print(f"RECOMMENDATION: Use Episode 12000 (Hit@10 {r1['hit10']:.4f} > {r0['hit10']:.4f})")
else:
    print(f"STATISTICAL TIE (within 0.5%). Both Hit@10 ~ {r0['hit10']:.4f}/{r1['hit10']:.4f}")
    print(f"Use Episode 12000 as primary — higher ILD ({r1['ild']:.4f} vs {r0['ild']:.4f})")
