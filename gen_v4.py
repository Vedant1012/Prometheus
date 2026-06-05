with open('compute_new_metrics_v3.py', 'r') as f:
    code = f.read()

code = code.replace(
    'artifacts/per_episode_slates_all.csv',
    'artifacts/per_episode_slates_fullpop.csv'
).replace(
    'artifacts/per_episode_new_metrics_v3.csv',
    'artifacts/per_episode_new_metrics_fullpop.csv'
).replace(
    'artifacts/new_metrics_all_models_v3.csv',
    'artifacts/new_metrics_all_models_fullpop.csv'
)

with open('compute_new_metrics_v4.py', 'w') as f:
    f.write(code)
print('Written: compute_new_metrics_v4.py')
