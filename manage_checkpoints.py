"""
Checkpoint Management Utility
View, resume, or delete training checkpoints
"""

import torch
from pathlib import Path
import argparse
import json

def list_checkpoints(models_dir="models"):
    """List all available checkpoints"""
    models_path = Path(models_dir)
    checkpoints = list(models_path.glob("*_checkpoint.pt"))
    
    if not checkpoints:
        print("❌ No checkpoints found")
        return
    
    print("="*70)
    print("📁 AVAILABLE CHECKPOINTS")
    print("="*70)
    
    for ckpt_path in checkpoints:
        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            model_name = ckpt_path.stem.replace('_checkpoint', '')
            
            print(f"\n📦 {model_name}")
            print(f"   File: {ckpt_path}")
            print(f"   Size: {ckpt_path.stat().st_size / 1024 / 1024:.2f} MB")
            print(f"   Epoch: {checkpoint['epoch'] + 1}/{checkpoint['config']['training']['num_epochs']}")
            print(f"   Best Val Acc: {checkpoint['best_val_acc']:.4f}")
            
            if 'history' in checkpoint:
                history = checkpoint['history']
                print(f"   Training History:")
                print(f"      Epochs completed: {len(history['train_loss'])}")
                if history['train_loss']:
                    print(f"      Last train loss: {history['train_loss'][-1]:.4f}")
                    print(f"      Last train acc: {history['train_acc'][-1]:.4f}")
                if history['val_loss']:
                    print(f"      Last val loss: {history['val_loss'][-1]:.4f}")
                    print(f"      Last val acc: {history['val_acc'][-1]:.4f}")
        
        except Exception as e:
            print(f"\n⚠️  {ckpt_path.name}: Error loading - {e}")
    
    print("\n" + "="*70)

def view_checkpoint(checkpoint_path):
    """View detailed checkpoint information"""
    ckpt_path = Path(checkpoint_path)
    
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    try:
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        print("="*70)
        print(f"📊 CHECKPOINT DETAILS: {ckpt_path.name}")
        print("="*70)
        
        print(f"\n🎯 Training Progress:")
        print(f"   Current Epoch: {checkpoint['epoch'] + 1}")
        print(f"   Total Epochs: {checkpoint['config']['training']['num_epochs']}")
        print(f"   Progress: {(checkpoint['epoch'] + 1) / checkpoint['config']['training']['num_epochs'] * 100:.1f}%")
        print(f"   Best Validation Accuracy: {checkpoint['best_val_acc']:.4f}")
        
        if 'history' in checkpoint:
            history = checkpoint['history']
            print(f"\n📈 Training History ({len(history['train_loss'])} epochs):")
            print(f"   {'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12}")
            print(f"   {'-'*60}")
            
            for i in range(len(history['train_loss'])):
                print(f"   {i+1:<8} {history['train_loss'][i]:<12.4f} "
                      f"{history['train_acc'][i]:<12.4f} {history['val_loss'][i]:<12.4f} "
                      f"{history['val_acc'][i]:<12.4f}")
        
        print(f"\n⚙️  Configuration:")
        print(f"   Batch Size: {checkpoint['config']['training']['batch_size']}")
        print(f"   Learning Rate: {checkpoint['config']['training']['learning_rate']}")
        print(f"   Early Stopping Patience: {checkpoint['config']['training']['early_stopping_patience']}")
        
        print("\n" + "="*70)
    
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")

def delete_checkpoint(checkpoint_path, confirm=True):
    """Delete a checkpoint file"""
    ckpt_path = Path(checkpoint_path)
    
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    if confirm:
        response = input(f"⚠️  Delete {ckpt_path.name}? (yes/no): ")
        if response.lower() != 'yes':
            print("❌ Cancelled")
            return
    
    try:
        ckpt_path.unlink()
        print(f"✅ Deleted: {ckpt_path}")
    except Exception as e:
        print(f"❌ Error deleting checkpoint: {e}")

def main():
    parser = argparse.ArgumentParser(description='Checkpoint Management Utility')
    parser.add_argument('--list', action='store_true', help='List all checkpoints')
    parser.add_argument('--view', type=str, help='View checkpoint details')
    parser.add_argument('--delete', type=str, help='Delete a checkpoint')
    parser.add_argument('--models-dir', type=str, default='models', help='Models directory')
    
    args = parser.parse_args()
    
    if args.list:
        list_checkpoints(args.models_dir)
    elif args.view:
        view_checkpoint(args.view)
    elif args.delete:
        delete_checkpoint(args.delete)
    else:
        # Default: list checkpoints
        list_checkpoints(args.models_dir)

if __name__ == "__main__":
    main()
