"""
Quick Fix: Force Python to reload the metrics module
Run this before training to clear the cache
"""

import sys
import os

# Remove cached modules
modules_to_remove = [key for key in sys.modules.keys() if 'metrics' in key.lower()]
for module in modules_to_remove:
    del sys.modules[module]

print(f"✅ Cleared {len(modules_to_remove)} cached modules")

# Clear __pycache__
import shutil
from pathlib import Path

pycache_dirs = list(Path('.').rglob('__pycache__'))
for pycache in pycache_dirs:
    try:
        shutil.rmtree(pycache)
        print(f"✅ Removed {pycache}")
    except Exception as e:
        print(f"⚠️  Could not remove {pycache}: {e}")

print("\n✅ Python cache cleared!")
print("Now run: python main.py --train")
