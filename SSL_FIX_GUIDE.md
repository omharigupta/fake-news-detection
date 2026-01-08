# SSL Certificate Fix Guide

## Problem
You're encountering SSL certificate verification errors when trying to download models from Hugging Face:
```
[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate
```

This is common in corporate environments where SSL certificates are intercepted by firewalls or proxies.

## Solutions (Try in Order)

### Solution 1: Use the Updated Code (Recommended)
I've already updated your code to bypass SSL verification. Simply run:

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Run the complete pipeline
python main.py --all
```

The following files have been updated with SSL bypass:
- `main.py`
- `src\training\advanced_trainer.py`
- `api\api.py`

### Solution 2: Set Environment Variables Manually
If Solution 1 doesn't work, set these environment variables before running:

```powershell
# In PowerShell
$env:CURL_CA_BUNDLE = ""
$env:REQUESTS_CA_BUNDLE = ""
$env:SSL_CERT_FILE = ""
$env:HF_HUB_DISABLE_SSL_VERIFY = "1"

# Then run your script
python main.py --all
```

### Solution 3: Download Models Manually
If SSL issues persist, download models manually and use them locally:

1. **Download DistilBERT manually:**
   - Go to: https://huggingface.co/distilbert-base-uncased/tree/main
   - Download these files:
     - `config.json`
     - `tokenizer_config.json`
     - `vocab.txt`
     - `tokenizer.json`
     - `pytorch_model.bin`
   
2. **Create local model directory:**
   ```powershell
   mkdir models\distilbert-base-uncased
   ```

3. **Move downloaded files to:**
   ```
   models\distilbert-base-uncased\
   ```

4. **Update `config\config.yaml`:**
   ```yaml
   models:
     distilbert:
       model_name: "models/distilbert-base-uncased"  # Change from "distilbert-base-uncased"
   ```

### Solution 4: Use pip with --trusted-host
If you need to install packages, use:

```powershell
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org <package-name>
```

### Solution 5: Configure Corporate Proxy
If you're behind a corporate proxy, set proxy environment variables:

```powershell
$env:HTTP_PROXY = "http://your-proxy:port"
$env:HTTPS_PROXY = "http://your-proxy:port"
```

## Quick Test
Run this to verify SSL bypass is working:

```powershell
python fix_ssl.py
```

## Running the Project

### Option 1: Complete Pipeline
```powershell
python main.py --all
```

### Option 2: Step by Step
```powershell
# Step 1: Preprocessing only
python main.py --preprocess

# Step 2: Training only
python main.py --train
```

### Option 3: Individual Scripts
```powershell
# Preprocessing
python src\src\preprocessing.py

# Training
python src\training\advanced_trainer.py

# API (after training)
python api\api.py
```

## Fixing the API Module Error

The API import error has been fixed. The issue was that when running `python api\api.py`, Python couldn't find the `src` module. 

I've updated `api\api.py` to add the project root to the Python path:

```python
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
```

Now you can run the API from anywhere:
```powershell
python api\api.py
```

## Verification Steps

1. **Check environment variables:**
   ```powershell
   echo $env:HF_HUB_DISABLE_SSL_VERIFY
   # Should output: 1
   ```

2. **Test imports:**
   ```powershell
   python -c "import os; os.environ['HF_HUB_DISABLE_SSL_VERIFY']='1'; from transformers import DistilBertTokenizer; print('Success!')"
   ```

3. **Run preprocessing first:**
   ```powershell
   python main.py --preprocess
   ```
   This should complete without downloading any models.

4. **Then run training:**
   ```powershell
   python main.py --train
   ```

## Alternative: Use Offline Mode

If you have models cached somewhere else, you can use transformers offline mode:

```powershell
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
```

## Troubleshooting

### Issue: Still getting SSL errors
**Solution:** Try using a VPN or mobile hotspot to bypass corporate firewall

### Issue: Models downloading very slowly
**Solution:** Download models manually (Solution 3 above)

### Issue: Git warnings
**Solution:** These are just warnings and won't affect training. To fix:
```powershell
# Install Git for Windows from: https://git-scm.com/download/win
# Or set environment variable:
$env:GIT_PYTHON_REFRESH = "quiet"
```

### Issue: MLflow warnings about filesystem backend
**Solution:** These are just warnings. To use SQLite instead:
```yaml
# In config/config.yaml
mlflow:
  tracking_uri: "sqlite:///mlflow.db"  # Change from "./mlruns"
```

## Contact & Support

If issues persist:
1. Check if you can access https://huggingface.co in your browser
2. Try downloading a small file from Hugging Face manually
3. Contact your IT department about SSL certificate issues
4. Use Solution 3 (manual download) as a workaround

## Summary of Changes Made

1. ✅ Added SSL bypass to `main.py`
2. ✅ Added SSL bypass to `src\training\advanced_trainer.py`
3. ✅ Fixed module import in `api\api.py`
4. ✅ Created `fix_ssl.py` helper script

You should now be able to run the complete pipeline without SSL errors!
