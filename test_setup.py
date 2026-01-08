"""
Simple test script to verify the setup and run preprocessing
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("="*60)
print("Testing Fake News Detection System Setup")
print("="*60)

# Test 1: Check data directories
print("\n1. Checking data directories...")
data_dir = project_root / "data" / "data" / "raw"
if data_dir.exists():
    print(f"   ✓ Data directory exists: {data_dir}")
    
    liar_dir = data_dir / "Lair"
    if liar_dir.exists():
        print(f"   ✓ LIAR dataset found")
        train_file = liar_dir / "train.tsv"
        test_file = liar_dir / "test.tsv"
        if train_file.exists():
            print(f"   ✓ train.tsv exists ({train_file.stat().st_size} bytes)")
        if test_file.exists():
            print(f"   ✓ test.tsv exists ({test_file.stat().st_size} bytes)")
    
    fnn_dir = data_dir / "Fakenewsnet"
    if fnn_dir.exists():
        print(f"   ✓ FakeNewsNet dataset found")
        csv_files = list(fnn_dir.glob("*.csv"))
        print(f"   ✓ Found {len(csv_files)} CSV files")
else:
    print(f"   ✗ Data directory not found: {data_dir}")

# Test 2: Run preprocessing
print("\n2. Running preprocessing...")
try:
    # Import and run preprocessing
    sys.path.insert(0, str(project_root / "src" / "src"))
    from preprocessing import run_preprocessing_pipeline
    
    run_preprocessing_pipeline()
    print("   ✓ Preprocessing completed successfully!")
    
except Exception as e:
    print(f"   ✗ Preprocessing failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Check output
print("\n3. Checking output files...")
processed_dir = project_root / "data" / "processed"
if processed_dir.exists():
    train_clean = processed_dir / "train_clean.csv"
    test_clean = processed_dir / "test_clean.csv"
    
    if train_clean.exists():
        print(f"   ✓ train_clean.csv created ({train_clean.stat().st_size} bytes)")
    else:
        print(f"   ✗ train_clean.csv not found")
    
    if test_clean.exists():
        print(f"   ✓ test_clean.csv created ({test_clean.stat().st_size} bytes)")
    else:
        print(f"   ✗ test_clean.csv not found")
else:
    print(f"   ✗ Processed directory not found")

print("\n" + "="*60)
print("Setup test complete!")
print("="*60)
