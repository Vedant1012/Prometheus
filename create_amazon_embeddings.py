import pandas as pd
import joblib
import os
import json
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

print("--- Starting Amazon Item Embedding Generation ---")

PROCESSED_DATA_DIR = 'data/processed'
ARTIFACTS_DIR = 'artifacts'
# The generated embeddings will be saved here
OUTPUT_PATH = os.path.join(ARTIFACTS_DIR, 'amazon_item_embeddings.pkl')

# Found this file in data/raw/
META_FILE = 'data/raw/meta_CDs_and_Vinyl.json'

def main():
    # 1. Get all valid items from your 80/20 splits
    try:
        train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'amazon_train_df.csv'))
        test_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'amazon_test_df.csv'))
    except FileNotFoundError:
        print("ERROR: Could not find the amazon train/test CSVs. Run the prep script first!")
        return

    all_items_df = pd.concat([train_df, test_df], ignore_index=True)
    valid_items = set(all_items_df['itemId'].unique())
    print(f"Found {len(valid_items)} unique items in the Amazon dataset.")

    # 2. Extract categories and titles from the metadata
    print("Extracting categories and titles from metadata...")
    item_content = {}
    
    if not os.path.exists(META_FILE):
        print(f"ERROR: Could not find metadata file at {META_FILE}")
        # Try checking for a .gz version just in case
        if os.path.exists(META_FILE + ".gz"):
             META_FILE_GZ = META_FILE + ".gz"
             print(f"Found {META_FILE_GZ}, proceeding with gzip...")
             import gzip
             with gzip.open(META_FILE_GZ, 'rt', encoding='utf-8') as f:
                 parse_json(f, valid_items, item_content)
        else:
            return
    else:
        with open(META_FILE, 'r', encoding='utf-8') as f:
            parse_json(f, valid_items, item_content)

    # Fallback for any item in the dataset missing from metadata
    missing = valid_items - set(item_content.keys())
    for asin in missing:
        item_content[asin] = "Music. " + str(asin)
    
    print(f"Items using fallback text (metadata missing): {len(missing)}")

    # 3. Generate the SBERT Embeddings
    print("Loading Sentence-BERT model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    item_ids = list(item_content.keys())
    contents = [item_content[i] for i in item_ids]

    print("Encoding item content into vectors... (This will take a bit)")
    # --- UPDATED: Added batch_size and normalize_embeddings ---
    embeddings = model.encode(
        contents, 
        batch_size=512,
        show_progress_bar=True, 
        normalize_embeddings=True
    )

    # 4. Create and save the exact Joblib Dictionary format
    print("Packaging into dictionary format...")
    embedding_map = {item_ids[i]: embeddings[i] for i in range(len(item_ids))}

    if not os.path.exists(ARTIFACTS_DIR):
        os.makedirs(ARTIFACTS_DIR)

    print(f"Saving embedding map to {OUTPUT_PATH}...")
    joblib.dump(embedding_map, OUTPUT_PATH)

    print(f"\n✅ Success! Amazon embedding dictionary created with {len(embedding_map)} vectors.")

def parse_json(f, valid_items, item_content):
    for line in tqdm(f, desc="Parsing JSON"):
        try:
            item = json.loads(line)
            asin = item.get('asin', '')
            
            if asin in valid_items:
                title = item.get('title', '')
                
                # Flatten Amazon's category hierarchy into a genre-like string
                categories = item.get('categories', [])
                cat_string = ""
                if categories and len(categories) > 0:
                    cat_string = ", ".join(categories[0])
                    
                # Mimic the MovieLens format: "Categories. Title"
                content_str = f"{cat_string}. {title}".strip()
                item_content[asin] = content_str
        except json.JSONDecodeError:
            continue

if __name__ == "__main__":
    main()
