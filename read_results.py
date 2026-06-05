import pandas as pd
import os

if os.path.exists('artifacts/eval_fullpop.csv'):
    df = pd.read_csv('artifacts/eval_fullpop.csv')
    print('Columns:', df.columns.tolist())
    print()
    # Sort to make it readable
    df = df.sort_values(by=['model'])
    print(df.to_string(index=False))
else:
    print("File artifacts/eval_fullpop.csv not found.")
