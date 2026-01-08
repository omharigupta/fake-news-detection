"""
SSL Certificate Fix for Hugging Face Downloads
Run this script before training to disable SSL verification
"""

import os
import ssl
import certifi

# Disable SSL verification for Hugging Face
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''

# Set environment variable to disable SSL verification in transformers
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'

print("SSL verification disabled for Hugging Face downloads")
print("Environment variables set:")
print(f"  HF_HUB_DISABLE_SSL_VERIFY = {os.environ.get('HF_HUB_DISABLE_SSL_VERIFY')}")
print("\nYou can now run your training script.")
