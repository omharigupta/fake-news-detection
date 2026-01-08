"""
Simple trainer - Train one model at a time
Good for testing without GPU
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
from torch.optim import AdamW
import argparse

# Import from original working code
sys.path.insert(0, str(project_root / "src" / "src"))
from train import BiLSTM, FakeNewsLSTMDataset

def train_bilstm_simple():
    """Train just the BiLSTM model - fast and works on CPU"""
    print("="*60)
    print("Training BiLSTM Model (Original - Fast)")
    print("="*60)
    
    # This uses your original working code
    import subprocess
    result = subprocess.run(
        [sys.executable, "src/src/train.py"],
        cwd=project_root,
        capture_output=True,
        text=True
    )
    
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    
    print("\n" + "="*60)
    print("BiLSTM Training Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Test model: python src\\src\\test.py")
    print("2. Visualize: python src\\src\\visualize.py")
    print("3. Check results in: output1/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simple Model Trainer')
    parser.add_argument(
        '--model',
        type=str,
        default='bilstm',
        choices=['bilstm'],
        help='Model to train (currently only bilstm supported)'
    )
    
    args = parser.parse_args()
    
    if args.model == 'bilstm':
        train_bilstm_simple()
    
    print("\n✅ Training completed!")
    print("\nFor advanced models (BERT, RoBERTa), you need:")
    print("  - GPU with CUDA")
    print("  - 8GB+ RAM")
    print("  - 1-2 hours training time")
    print("\nRun: python src\\training\\advanced_trainer.py")
