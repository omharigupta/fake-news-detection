# import pandas as pd
# from src.text_clean import clean_text
# from pathlib import Path

# def preprocess_csv(file_path, save_path):
#     """
#     Reads TSV/CSV, cleans the statement column, and saves processed file.
#     """
#     # 1. The Liar dataset usually has no header. 
#     # We define the standard column names for this dataset.
#     columns = [
#         'id', 'label', 'statement', 'subject', 'speaker', 
#         'job', 'state', 'party', 'barely_true', 'false', 
#         'half_true', 'mostly_true', 'pants_on_fire', 'context'
#     ]
    
#     try:
#         # Load with names=columns and header=None if the file lacks a header row
#         df = pd.read_csv(file_path, sep='\t', names=columns, header=None)
        
#         # 2. Use 'statement' (the column name we just assigned) instead of 'text'
#         if 'statement' in df.columns:
#             df['statement'] = df['statement'].apply(clean_text)
#         else:
#             print(f"Error: Could not find statement column in {file_path}")
#             return

#         # Create directory if it doesn't exist
#         Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
#         # Save processed data
#         df.to_csv(save_path, index=False)
#         print(f"Processed file saved at {save_path}")
        
#     except Exception as e:
#         print(f"An error occurred: {e}")

# if __name__ == "__main__":
#     # Ensure paths are correct relative to your project root
#     preprocess_csv("data/raw/Lair/train.tsv", "data/processed/train_clean.csv")
#     preprocess_csv("data/raw/Lair/test.tsv", "data/processed/test_clean.csv")


import pandas as pd
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from text_clean import clean_text

# --- CONFIGURATION ---
DATA_CONFIG = {
    "liar_train": "data/data/raw/Lair/train.tsv",
    "liar_test": "data/data/raw/Lair/test.tsv",
    "fakenewsnet_path": "data/data/raw/FakeNewsNet/dataset.csv",
    "save_dir": "data/processed/",
    "test_size": 0.2,  # 80% train, 20% test
    "random_state": 42
}

LIAR_COLUMNS = [
    'id', 'label', 'statement', 'subject', 'speaker', 
    'job', 'state', 'party', 'barely_true', 'false', 
    'half_true', 'mostly_true', 'pants_on_fire', 'context'
]

def load_and_standardize_liar(file_path):
    print(f"--- Loading LIAR Dataset: {file_path} ---")
    df = pd.read_csv(file_path, sep='\t', names=LIAR_COLUMNS, header=None)
    return df[['statement', 'label']].copy()

def load_and_standardize_fakenewsnet(base_path):
    print(f"--- Loading FakeNewsNet Dataset from: {base_path} ---")
    
    # Load all four CSV files
    files = {
        'BuzzFeed_fake': os.path.join(base_path, 'BuzzFeed_fake_news_content.csv'),
        'BuzzFeed_real': os.path.join(base_path, 'BuzzFeed_real_news_content.csv'),
        'PolitiFact_fake': os.path.join(base_path, 'PolitiFact_fake_news_content.csv'),
        'PolitiFact_real': os.path.join(base_path, 'PolitiFact_real_news_content.csv')
    }
    
    dfs = []
    for name, file_path in files.items():
        if os.path.exists(file_path):
            df_temp = pd.read_csv(file_path)
            # Add label based on filename
            if 'fake' in name:
                df_temp['label'] = 'fake'
            else:
                df_temp['label'] = 'real'
            dfs.append(df_temp)
            print(f"  Loaded {name}: {len(df_temp)} articles")
    
    # Combine all dataframes
    df = pd.concat(dfs, ignore_index=True)
    
    # Standardize column names - try different possible column names
    if 'title' in df.columns:
        df = df.rename(columns={'title': 'statement'})
    elif 'text' in df.columns:
        df = df.rename(columns={'text': 'statement'})
    elif 'content' in df.columns:
        df = df.rename(columns={'content': 'statement'})
    
    # If statement column still doesn't exist, create it from available columns
    if 'statement' not in df.columns:
        # Try to find any text column
        text_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in ['title', 'text', 'content', 'article'])]
        if text_cols:
            df['statement'] = df[text_cols[0]]
        else:
            print(f"Warning: Could not find text column. Available columns: {df.columns.tolist()}")
            df['statement'] = ''
    
    return df[['statement', 'label']].copy()

def run_preprocessing_pipeline():
    """
    Full Pipeline: Load -> Standardize -> Clean -> Stratified Split -> Save
    """
    print("Execution Started: Multi-Source Data Integration Pipeline")
    
    try:
        # 1. DATA ACQUISITION
        liar_train = load_and_standardize_liar(DATA_CONFIG["liar_train"])
        liar_test = load_and_standardize_liar(DATA_CONFIG["liar_test"])
        
        combined_list = [liar_train, liar_test]
        
        # Check if FakeNewsNet directory exists
        fakenewsnet_dir = "data/data/raw/Fakenewsnet"
        if os.path.exists(fakenewsnet_dir):
            fnn_df = load_and_standardize_fakenewsnet(fakenewsnet_dir)
            combined_list.append(fnn_df)
        
        df_all = pd.concat(combined_list, ignore_index=True)

        # 2. DATA CLEANING & NORMALIZATION
        print("Status: Cleaning text and normalizing labels...")
        df_all['statement'] = df_all['statement'].fillna("").astype(str).apply(clean_text)
        
        # Standardize labels to lowercase and remove spaces for accurate splitting
        df_all['label'] = df_all['label'].astype(str).str.lower().str.strip()
        
        # Remove any null statements that resulted from cleaning
        df_all = df_all[df_all['statement'] != ""].dropna()

        # 3. STRATIFIED SPLIT (Training/Evaluation)
        print("Status: Performing Stratified Shuffle Split...")
        # Stratify=df_all['label'] ensures class balance is identical in both sets
        train_df, test_df = train_test_split(
            df_all, 
            test_size=DATA_CONFIG["test_size"], 
            random_state=DATA_CONFIG["random_state"],
            stratify=df_all['label']
        )

        # 4. DATA AUDIT & REPORTING
        print("\n" + "="*40)
        print("FINAL PIPELINE AUDIT REPORT")
        print("="*40)
        print(f"Total Combined Records: {len(df_all)}")
        print(f"Training Set Shape:     {train_df.shape}")
        print(f"Testing Set Shape:      {test_df.shape}")
        print("\nLabel Distribution in Final Dataset:")
        print(df_all['label'].value_counts())
        print("="*40 + "\n")

        # 5. PERSISTENCE (SAVE)
        save_path = Path(DATA_CONFIG["save_dir"])
        save_path.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(save_path / "train_clean.csv", index=False)
        test_df.to_csv(save_path / "test_clean.csv", index=False)
        
        print(f"Success: Processed datasets saved in {save_path}")

    except Exception as e:
        print(f"PIPELINE FAILURE: {str(e)}")

if __name__ == "__main__":
    run_preprocessing_pipeline()