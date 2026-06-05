# project_prometheus/src/imitation_learning/extract_expert_slates.py

import pandas as pd
import os
from tqdm import tqdm

# --- 1. SETUP & CONFIGURATION ---
DATA_PATH = 'data/processed/'
ARTIFACTS_PATH = 'artifacts/'
TRAIN_FILE = os.path.join(DATA_PATH, 'train_df.csv')
OUTPUT_FILE = os.path.join(ARTIFACTS_PATH, 'expert_slates.csv')

# --- Expert Criteria from Project Alpha ---
RATING_COUNT_THRESHOLD = 500
AVG_RATING_THRESHOLD = 4.0
SLATE_SIZE = 10

def extract_slates():
    """
    Identifies expert users and extracts all possible sequential 10-item slates
    from their chronological interaction history.
    """
    print("--- Starting Expert Slate Extraction ---")
    
    # --- 2. LOAD DATA ---
    try:
        print(f"Loading training data from {TRAIN_FILE}...")
        train_df = pd.read_csv(TRAIN_FILE)
        print("Data loaded successfully.")
    except FileNotFoundError:
        print(f"ERROR: Could not find the file {TRAIN_FILE}.")
        return

    # --- 3. IDENTIFY EXPERT USERS (Same logic as before) ---
    print("Identifying expert users...")
    user_stats = train_df.groupby('userId').agg(
        rating_count=('rating', 'size'),
        avg_rating=('rating', 'mean')
    )
    expert_users_df = user_stats[
        (user_stats['rating_count'] > RATING_COUNT_THRESHOLD) &
        (user_stats['avg_rating'] > AVG_RATING_THRESHOLD)
    ]
    expert_user_ids = set(expert_users_df.index)
    
    if not expert_user_ids:
        print("ERROR: No expert users found.")
        return
        
    print(f"Found {len(expert_user_ids)} expert user IDs.")
    
    expert_trajectories_df = train_df[train_df['userId'].isin(expert_user_ids)]

    # --- 4. EXTRACT SLATES USING A SLIDING WINDOW ---
    print("Extracting slates from expert trajectories...")
    all_slates = []
    
    # Group by user and process each user's history
    user_groups = expert_trajectories_df.groupby('userId')
    
    for user_id, history in tqdm(user_groups, desc="Processing Experts"):
        # Ensure history is sorted by time
        history = history.sort_values(by='timestamp')
        movie_ids = history['movieId'].tolist()
        
        # Use a sliding window to create slates
        if len(movie_ids) >= SLATE_SIZE:
            for i in range(len(movie_ids) - SLATE_SIZE + 1):
                slate = movie_ids[i:i + SLATE_SIZE]
                all_slates.append({'userId': user_id, 'slate': slate})
    
    if not all_slates:
        print("ERROR: No slates could be extracted.")
        return

    # --- 5. SAVE THE RESULTS ---
    slates_df = pd.DataFrame(all_slates)
    # Convert slate list to a space-separated string for easy CSV storage
    slates_df['slate'] = slates_df['slate'].apply(lambda x: ' '.join(map(str, x)))
    
    print(f"\nExtracted a total of {len(slates_df)} expert slates.")
    slates_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Expert slates saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    extract_slates()