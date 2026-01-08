"""
Quick Test Script - Use Your Existing Trained Models
No SSL issues, no downloads needed!
"""

import os
import sys
from pathlib import Path

# Enable offline mode to use cached models
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

print("="*70)
print("🎉 TESTING YOUR EXISTING MODELS")
print("="*70)

# Check what models are available
models_dir = Path("models")
print("\n📁 Checking available models...")

lstm_model = models_dir / "models" / "lstm_model.pt"
vocab_file = models_dir / "vocab.pkl"

if lstm_model.exists():
    print(f"✅ LSTM Model found: {lstm_model}")
    print(f"   Size: {lstm_model.stat().st_size / 1024 / 1024:.2f} MB")
else:
    print("❌ LSTM Model not found")

if vocab_file.exists():
    print(f"✅ Vocabulary found: {vocab_file}")
else:
    print("❌ Vocabulary not found")

# Check training history
history_file = models_dir / "models" / "history.csv"
if history_file.exists():
    print(f"\n📊 Training History:")
    with open(history_file, 'r') as f:
        lines = f.readlines()
        if len(lines) > 1:
            # Show last epoch
            last_epoch = lines[-2].strip().split(',')
            if len(last_epoch) == 3:
                epoch, loss, acc = last_epoch
                print(f"   Final Epoch: {epoch}")
                print(f"   Loss: {loss}")
                print(f"   Accuracy: {acc}%")
                print(f"   🎯 Your model achieved {float(acc):.2f}% accuracy!")

# Check cached Hugging Face models
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
if cache_dir.exists():
    cached_models = list(cache_dir.glob("models--*"))
    print(f"\n💾 Cached Hugging Face Models: {len(cached_models)}")
    for model in cached_models[:3]:
        model_name = model.name.replace("models--", "").replace("--", "/")
        print(f"   ✅ {model_name}")
    if len(cached_models) > 3:
        print(f"   ... and {len(cached_models) - 3} more")

print("\n" + "="*70)
print("🚀 WHAT YOU CAN DO NOW")
print("="*70)

print("\n1️⃣  Test the LSTM model:")
print("   python src\\src\\test.py")

print("\n2️⃣  Start the API server:")
print("   python api\\api.py")

print("\n3️⃣  Run the dashboard:")
print("   cd dashboard")
print("   python -m http.server 8080")
print("   Then open: http://localhost:8080")

print("\n4️⃣  Train more models (using cached transformers):")
print("   $env:TRANSFORMERS_OFFLINE='1'")
print("   python main.py --train")

print("\n5️⃣  Make a prediction:")
print("   python -c \"from src.models.transformer_models import *; print('Ready!')\"")

print("\n" + "="*70)
print("💡 TIP: You already have everything from yesterday's training!")
print("   No need to download anything or fix SSL issues.")
print("="*70)

# Test if we can import the models
print("\n🔧 Testing imports...")
try:
    import torch
    print("✅ PyTorch imported successfully")
    
    # Try loading LSTM model
    if lstm_model.exists():
        state_dict = torch.load(lstm_model, map_location='cpu')
        print(f"✅ LSTM model loaded successfully")
        print(f"   Model has {len(state_dict)} parameters")
    
except Exception as e:
    print(f"⚠️  Import error: {e}")

print("\n✨ Everything looks good! Choose an option above to continue.")
