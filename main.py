"""
Main execution script for the entire pipeline
Run this to execute the complete workflow
"""

import os
import ssl
import warnings

# Aggressive SSL certificate bypass
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
os.environ['PYTHONHTTPSVERIFY'] = '0'

# Disable SSL warnings
warnings.filterwarnings('ignore', message='Unverified HTTPS request')
ssl._create_default_https_context = ssl._create_unverified_context

# Patch requests to disable SSL verification
try:
    import requests
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    original_request = requests.Session.request
    def patched_request(self, method, url, **kwargs):
        kwargs['verify'] = False
        return original_request(self, method, url, **kwargs)
    requests.Session.request = patched_request
except:
    pass

import argparse
import logging
from pathlib import Path
import sys

# Add project root and src directories to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src" / "src"))

# Change to project root directory
os.chdir(project_root)

from preprocessing import run_preprocessing_pipeline
from src.training.advanced_trainer import AdvancedTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='MTech Fake News Detection System - Main Pipeline'
    )
    
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Run data preprocessing'
    )
    
    parser.add_argument(
        '--train',
        action='store_true',
        help='Train models'
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run complete pipeline (preprocess + train)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    if args.all or args.preprocess:
        logger.info("="*50)
        logger.info("STEP 1: DATA PREPROCESSING")
        logger.info("="*50)
        run_preprocessing_pipeline()
    
    if args.all or args.train:
        logger.info("\n" + "="*50)
        logger.info("STEP 2: MODEL TRAINING")
        logger.info("="*50)
        trainer = AdvancedTrainer(config_path=args.config)
        results = trainer.train_all_models()
        
        logger.info("\n" + "="*50)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*50)
        
        # Print summary
        logger.info("\nModel Performance Summary:")
        for model_name, result in results.items():
            logger.info(f"\n{model_name.upper()}:")
            logger.info(f"  Test Accuracy: {result['test_acc']:.4f}")
            logger.info(f"  F1 Score: {result['test_metrics']['f1']:.4f}")
    
    if not (args.all or args.preprocess or args.train):
        parser.print_help()


if __name__ == "__main__":
    main()
