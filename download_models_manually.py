"""
Download Hugging Face Models Manually (Alternative to SSL Fix)
This script helps you download models without SSL verification issues
"""

import os
import sys
from pathlib import Path
import json

print("="*70)
print("MANUAL MODEL DOWNLOAD GUIDE")
print("="*70)
print("\nSince SSL verification is causing issues, you have 2 options:\n")

print("OPTION 1: Use Mobile Hotspot or VPN")
print("-" * 70)
print("1. Connect to a mobile hotspot or VPN")
print("2. Run: python main.py --train")
print("3. This bypasses corporate SSL interception\n")

print("OPTION 2: Download Models Manually")
print("-" * 70)
print("\nFor DistilBERT (required by your config):")
print("\n1. Go to: https://huggingface.co/distilbert-base-uncased/tree/main")
print("\n2. Download these files:")
files_to_download = [
    "config.json",
    "tokenizer_config.json", 
    "vocab.txt",
    "tokenizer.json",
    "pytorch_model.bin"
]
for f in files_to_download:
    print(f"   ✓ {f}")

print("\n3. Create directory structure:")
model_dir = Path("models/distilbert-base-uncased")
print(f"   mkdir {model_dir}")

print("\n4. Move all downloaded files to:")
print(f"   {model_dir.absolute()}")

print("\n5. The directory should look like:")
print(f"   {model_dir}/")
for f in files_to_download:
    print(f"     ├── {f}")

print("\n6. Update config/config.yaml:")
print("   Change:")
print('     model_name: "distilbert-base-uncased"')
print("   To:")
print('     model_name: "models/distilbert-base-uncased"')

print("\n" + "="*70)
print("OPTION 3: Use Cached Models (If Available)")
print("="*70)
print("\nCheck if models are already cached:")
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
print(f"Cache location: {cache_dir}")

if cache_dir.exists():
    cached_models = list(cache_dir.glob("models--*"))
    if cached_models:
        print(f"\nFound {len(cached_models)} cached models:")
        for model in cached_models[:5]:  # Show first 5
            print(f"  - {model.name}")
        print("\nYou might already have the models cached!")
        print("Try running with TRANSFORMERS_OFFLINE=1:")
        print("  $env:TRANSFORMERS_OFFLINE='1'")
        print("  python main.py --train")
    else:
        print("\nNo cached models found.")
else:
    print("\nCache directory doesn't exist yet.")

print("\n" + "="*70)
print("OPTION 4: Use Alternative Models")
print("="*70)
print("\nIf you can't download DistilBERT, modify config/config.yaml:")
print("\nChange use_models to only use LSTM:")
print("  use_models:")
print("    - lstm")
print("\nLSTM doesn't require downloading from Hugging Face!")

print("\n" + "="*70)
print("RECOMMENDED APPROACH")
print("="*70)
print("\n1. Try running with the updated SSL bypass:")
print("   python main.py --train")
print("\n2. If that fails, use mobile hotspot (Option 1)")
print("\n3. If that's not possible, download manually (Option 2)")
print("\n4. Last resort: Use LSTM only (Option 4)")

print("\n" + "="*70)
print("\nPress Ctrl+C to exit...")
print("="*70)

# Create the model directory structure
model_dir = Path("models/distilbert-base-uncased")
model_dir.mkdir(parents=True, exist_ok=True)
print(f"\n✓ Created directory: {model_dir}")

# Create a README in the models directory
readme_path = model_dir / "README.md"
readme_content = """# Manual Model Download

Place the following files here:
- config.json
- tokenizer_config.json
- vocab.txt
- tokenizer.json
- pytorch_model.bin

Download from: https://huggingface.co/distilbert-base-uncased/tree/main

After downloading, update config/config.yaml:
```yaml
models:
  distilbert:
    model_name: "models/distilbert-base-uncased"
```
"""

with open(readme_path, 'w') as f:
    f.write(readme_content)

print(f"✓ Created README: {readme_path}")
print("\nSetup complete! Follow the instructions above.")
