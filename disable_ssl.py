"""
Aggressive SSL Certificate Bypass for Hugging Face
This patches the requests library to disable SSL verification
"""

import os
import ssl
import warnings

# Set environment variables
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
os.environ['PYTHONHTTPSVERIFY'] = '0'

# Disable SSL warnings
warnings.filterwarnings('ignore', message='Unverified HTTPS request')

# Monkey patch SSL context
ssl._create_default_https_context = ssl._create_unverified_context

# Patch requests library
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.poolmanager import PoolManager
    import urllib3
    
    # Disable SSL warnings
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    # Create custom adapter that disables SSL verification
    class SSLAdapter(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            kwargs['ssl_version'] = ssl.PROTOCOL_TLS
            kwargs['cert_reqs'] = ssl.CERT_NONE
            kwargs['assert_hostname'] = False
            return super().init_poolmanager(*args, **kwargs)
    
    # Patch requests session
    original_request = requests.Session.request
    
    def patched_request(self, method, url, **kwargs):
        kwargs['verify'] = False
        return original_request(self, method, url, **kwargs)
    
    requests.Session.request = patched_request
    
    print("✓ SSL verification disabled for requests library")
except Exception as e:
    print(f"Warning: Could not patch requests library: {e}")

# Patch huggingface_hub
try:
    import huggingface_hub
    from huggingface_hub import constants
    
    # Set offline mode to False but disable SSL
    constants.HF_HUB_DISABLE_SSL_VERIFY = True
    
    print("✓ SSL verification disabled for huggingface_hub")
except Exception as e:
    print(f"Warning: Could not patch huggingface_hub: {e}")

print("\n" + "="*60)
print("SSL VERIFICATION COMPLETELY DISABLED")
print("="*60)
print("Environment variables set:")
print(f"  HF_HUB_DISABLE_SSL_VERIFY = {os.environ.get('HF_HUB_DISABLE_SSL_VERIFY')}")
print(f"  PYTHONHTTPSVERIFY = {os.environ.get('PYTHONHTTPSVERIFY')}")
print("\nYou can now import transformers and download models.")
print("="*60 + "\n")
