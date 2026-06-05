import pandas as pd
scores = pd.read_csv("artifacts/per_episode_scores.csv")
ml25m = scores[scores["dataset"]=="ML-25M"]
for m in sorted(ml25m["model"].unique()):
    print(repr(m))
