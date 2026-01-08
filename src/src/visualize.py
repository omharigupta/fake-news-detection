import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import pickle
import os
from train import BiLSTM, FakeNewsLSTMDataset
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

def run_visualizations():
    output_dir = "output1"
    os.makedirs(output_dir, exist_ok=True)
    
    train_df = pd.read_csv("data/processed/train_clean.csv")
    history = pd.read_csv(f"{output_dir}/training_history.csv")
    train_df['label_str'] = train_df['label'].astype(str).str.lower().str.strip()
    
    sns.set_theme(style="whitegrid")

    # --- LIAR Distribution ---
    liar_cats = ['true', 'mostly-true', 'half-true', 'false', 'barely-true', 'pants-on-fire']
    liar_df = train_df[train_df['label_str'].isin(liar_cats)]
    if not liar_df.empty:
        plt.figure(figsize=(10, 6))
        sns.countplot(data=liar_df, x='label_str', palette='viridis', order=liar_cats)
        plt.title('LIAR Label Distribution')
        plt.savefig(f"{output_dir}/liar_distribution.png")
        plt.close()

    # --- FAKENEWSNET Distribution (The Fix) ---
    fnn_cats = ['real', 'fake', '1', '0', '1.0', '0.0']
    fnn_df = train_df[train_df['label_str'].isin(fnn_cats)]
    if not fnn_df.empty:
        plt.figure(figsize=(8, 6))
        sns.countplot(data=fnn_df, x='label_str', palette='magma')
        plt.title('FakeNewsNet Label Distribution')
        plt.savefig(f"{output_dir}/fakenewsnet_distribution.png")
        plt.close()

    # --- Curves ---
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=history, x='epoch', y='loss', marker='o', color='red').set_title('Training Loss')
    plt.savefig(f"{output_dir}/training_loss.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=history, x='epoch', y='accuracy', marker='s', color='green').set_title('Training Accuracy')
    plt.savefig(f"{output_dir}/training_accuracy.png")
    plt.close()

    print(f"All visuals saved to {output_dir}/")

if __name__ == "__main__":
    run_visualizations()