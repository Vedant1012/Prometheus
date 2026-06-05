# peek_slates.py — run this first, 5 seconds
import pandas as pd

slates = pd.read_csv("artifacts/per_episode_slates_all.csv")
print("Shape:", slates.shape)
print("Columns:", slates.columns.tolist())
print("\nFirst 3 rows:")
print(slates.head(3).to_string())
print("\nUnique models:", slates['model'].unique().tolist())
print("Sample slate value:", slates['slate'].iloc[0])
