#!/usr/bin/env python3
"""
create_yelp_embeddings.py — Generate SBERT embeddings for Yelp businesses.

Input:  data/raw/yelp_academic_dataset_business.json
        data/processed/yelp_train_df.csv + yelp_test_df.csv (for valid item IDs)
Output: artifacts/yelp_item_embeddings.pkl
"""

import pandas as pd
import joblib
import os
import json
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

BUSINESS_JSON = 'data/raw/yelp_academic_dataset_business.json'
TRAIN_CSV = 'data/processed/yelp_train_df.csv'
TEST_CSV = 'data/processed/yelp_test_df.csv'
OUTPUT_PATH = 'artifacts/yelp_item_embeddings.pkl'

def main():
    print("--- Starting Yelp Business Embedding Generation ---")

    # 1. Get all valid business IDs from train/test
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    all_items = set(pd.concat([train_df, test_df])['itemId'].unique())
    print(f"Found {len(all_items):,} unique businesses in the Yelp dataset.")

    # 2. Extract names and categories from business metadata
    print("Parsing business metadata...")
    item_content = {}
    with open(BUSINESS_JSON, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Parsing businesses"):
            try:
                biz = json.loads(line)
                biz_id = biz.get('business_id', '')
                if biz_id in all_items:
                    name = biz.get('name', '')
                    categories = biz.get('categories', '') or ''
                    # Format: "Categories. Name" — mirrors the MovieLens "Genres. Title" format
                    content_str = f"{categories}. {name}".strip()
                    item_content[biz_id] = content_str
            except json.JSONDecodeError:
                continue

    # Fallback for businesses missing from metadata
    missing = all_items - set(item_content.keys())
    for biz_id in missing:
        item_content[biz_id] = "Business. " + str(biz_id)
    print(f"Businesses with metadata: {len(all_items) - len(missing):,}")
    print(f"Businesses using fallback: {len(missing):,}")

    # 3. Generate SBERT embeddings
    print("Loading Sentence-BERT model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    item_ids = list(item_content.keys())
    contents = [item_content[i] for i in item_ids]

    print("Encoding business content into vectors...")
    embeddings = model.encode(
        contents,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # 4. Save
    embedding_map = {item_ids[i]: embeddings[i] for i in range(len(item_ids))}

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    joblib.dump(embedding_map, OUTPUT_PATH)
    print(f"\n✅ Yelp embedding dictionary created with {len(embedding_map):,} vectors.")

if __name__ == "__main__":
    main()
