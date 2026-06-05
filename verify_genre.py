import csv
from collections import Counter

genre_map = {}
with open('artifacts/movies.csv', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        genre_map[row['movieId']] = set(row['genres'].split('|')) if row['genres'] else set()

models = ['Pure AIRL — ML-25M', 'Kronos \u03bb=0.10 \u2014 ML-25M', 'Kronos \u03bb=0.25 \u2014 ML-25M', 'Kronos Full \u2014 ML-25M', 'Kronos \u03bb=0.75 \u2014 ML-25M']
conc = {m: [] for m in models}

with open('artifacts/per_episode_slates_all.csv', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        m = row['model']
        if m in conc:
            m_ids = row['slate'].split('|')
            all_genres = [genre_map.get(str(int(float(mid))), set()) for mid in m_ids if mid.strip()]
            genre_counts = Counter()
            for gset in all_genres:
                for g in gset:
                    genre_counts[g] += 1
            if genre_counts:
                conc[m].append(genre_counts.most_common(1)[0][1] / len(m_ids))
            else:
                conc[m].append(0.0)

for m in models:
    if conc[m]:
        print(f'{m}: {sum(conc[m])/len(conc[m])*100:.1f}%')
