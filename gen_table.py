import csv

datasets = ['ML-25M', 'ML-1M', 'Yelp']
files = ['final_publication_data/eval_kronos_all.csv', 'final_publication_data/eval_yelp_fullpop.csv', 
         'final_publication_data/eval_sasrec_ml25m.csv', 'final_publication_data/eval_sasrec_yelp.csv']

data = {}
for f in files:
    # Use latin-1 to avoid decoding errors and map substrings
    with open(f, encoding='latin-1') as fp:
        try:
            reader = csv.DictReader(fp)
            for row in reader:
                m_raw = row['model']
                m = m_raw
                ds = None
                if 'ML-25M' in m or 'ML25M' in m: ds = 'ML-25M'
                elif 'ML-1M' in m: ds = 'ML-1M'
                elif 'yelp' in m.lower(): ds = 'Yelp'
                
                # Normalize model name
                if 'Kronos Full' in m: m = 'Kronos Full'
                elif 'Kronos No-Context' in m: m = 'Kronos No-Context'
                elif 'Kronos' in m and '0.25' in m: m = 'Kronos λ=0.25'
                elif 'Pure AIRL' in m: m = 'Pure AIRL'
                elif 'Naive RL' in m: m = 'Naive RL'
                elif 'BC Baseline' in m: m = 'BC Baseline'
                elif 'DQN' in m: m = 'DQN'
                elif 'MMR' in m: m = 'MMR (λ=0.5)'
                elif 'DPP' in m: m = 'DPP (θ=0.5)'
                elif 'SASRec' in m: m = 'SASRec'
                
                if not ds: continue
                
                if m not in data: data[m] = {}
                data[m][ds] = row
        except Exception as e:
            print(f"Error reading {f}: {e}")

# Add PDPP 
data['PDPP'] = {'ML-25M': {'ndcg@10': '0.0594', 'ild': '0.3325', 'coverage': '0.0152', 'hit_rate': '0.2720'}}

models_ordered = [
    'MMR (λ=0.5)', 'DPP (θ=0.5)', 'PDPP', 
    'Pure AIRL', 'Naive RL', 'BC Baseline', 'SASRec', 'DQN',
    'Kronos No-Context', 'Kronos λ=0.25', 'Kronos Full'
]

def fmt(d, col):
    if d == '--': return '--'
    if col not in d: return '--'
    try:
        v = float(d[col])
        return f"{v:.4f}"
    except:
        return '--'

print("Table rows:")
for m in models_ordered:
    row_str = f'{m:<20}'
    for ds in datasets:
        d = data.get(m, {}).get(ds, '--')
        if d != '--':
            n = fmt(d, 'ndcg@10')
            i = fmt(d, 'ild')
            h = fmt(d, 'hit_rate')
            c = fmt(d, 'coverage')
            row_str += f' & {n} & {i} & {h} & {c}'
        else:
            row_str += f' & -- & -- & -- & --'
    print(row_str + ' \\\\')
