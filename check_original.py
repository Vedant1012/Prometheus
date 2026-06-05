import pandas as pd
import os

if os.path.exists('artifacts/eval_kronos_all.csv'):
    df = pd.read_csv('artifacts/eval_kronos_all.csv')
    print('Original results intact:')
    print(df[['model']].to_string(index=False))
    print(f'Rows: {len(df)}')
else:
    print("File artifacts/eval_kronos_all.csv not found.")
