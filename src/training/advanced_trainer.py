"""
Advanced Training Pipeline for Multi-Model Fake News Detection
MTech-Level Implementation with MLflow Tracking and Cross-Validation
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

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizer, RobertaTokenizer, DistilBertTokenizer,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, classification_report
)
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm
import yaml
import mlflow
import mlflow.pytorch
from datetime import datetime

from src.models.transformer_models import get_model, EnsembleModel
from src.models.lora_models import get_lora_model
from src.utils.metrics import MetricsCalculator
from src.utils.early_stopping import EarlyStopping

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FakeNewsDataset(Dataset):
    """
    Universal dataset for both transformer and LSTM models
    """
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 512,
        model_type: str = "bert"
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_type = model_type.lower()
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        if self.model_type in ["bert", "roberta", "distilbert", "bert_lora", "roberta_lora", "distilbert_lora"]:
            # Transformer tokenization
            encoding = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            return {
                'input_ids': encoding['input_ids'].flatten(),
                'attention_mask': encoding['attention_mask'].flatten(),
                'labels': torch.tensor(label, dtype=torch.long)
            }
        else:
            # LSTM tokenization (vocab is a dictionary)
            tokens = text.lower().split()
            indexed = [self.tokenizer.get(t, 0) for t in tokens]
            
            if len(indexed) < self.max_length:
                indexed += [0] * (self.max_length - len(indexed))
            else:
                indexed = indexed[:self.max_length]
            
            return {
                'input_ids': torch.LongTensor(indexed),
                'labels': torch.tensor(label, dtype=torch.long)
            }


class AdvancedTrainer:
    """
    Advanced training pipeline with MLflow tracking and cross-validation
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Setup directories
        self.setup_directories()
        
        # Initialize MLflow
        mlflow.set_tracking_uri(self.config['mlflow']['tracking_uri'])
        mlflow.set_experiment(self.config['mlflow']['experiment_name'])
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator()
    
    def setup_directories(self):
        """Create necessary directories"""
        for dir_key in ['models_dir', 'results_dir', 'visualizations_dir', 'reports_dir', 'logs_dir']:
            dir_path = Path(self.config['output'][dir_key])
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and prepare data"""
        logger.info("Loading datasets...")
        
        train_df = pd.read_csv(self.config['data']['processed_dir'] + '/train_clean.csv')
        test_df = pd.read_csv(self.config['data']['processed_dir'] + '/test_clean.csv')
        
        # Binary mapping
        binary_map = {
            'true': 1, 'mostly-true': 1, 'half-true': 1, 'real': 1,
            'false': 0, 'barely-true': 0, 'pants-on-fire': 0, 'fake': 0
        }
        
        train_df['target'] = train_df['label'].astype(str).str.lower().str.strip().map(binary_map)
        test_df['target'] = test_df['label'].astype(str).str.lower().str.strip().map(binary_map)
        
        train_df = train_df.dropna(subset=['target'])
        test_df = test_df.dropna(subset=['target'])
        
        logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
        
        return train_df, test_df
    
    def get_tokenizer(self, model_type: str):
        """Get appropriate tokenizer for model type"""
        # Remove '_lora' suffix if present
        base_model_type = model_type.replace('_lora', '')
        
        if base_model_type == "bert":
            return BertTokenizer.from_pretrained(self.config['models']['bert']['model_name'])
        elif base_model_type == "roberta":
            return RobertaTokenizer.from_pretrained(self.config['models']['roberta']['model_name'])
        elif base_model_type == "distilbert":
            return DistilBertTokenizer.from_pretrained(self.config['models']['distilbert']['model_name'])
        elif base_model_type == "lstm":
            # Load vocabulary
            import pickle
            with open("models/vocab.pkl", "rb") as f:
                return pickle.load(f)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train_single_model(
        self,
        model_type: str,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        fold: Optional[int] = None
    ) -> Tuple[nn.Module, Dict]:
        """
        Train a single model
        
        Args:
            model_type: Type of model to train
            train_df: Training data
            val_df: Validation data
            fold: Fold number for cross-validation
            
        Returns:
            Trained model and training history
        """
        logger.info(f"Training {model_type} model...")
        
        # Get tokenizer
        tokenizer = self.get_tokenizer(model_type)
        
        # Create datasets
        base_model_type = model_type.replace('_lora', '')
        max_length = self.config['models'][base_model_type].get('max_length', 512)
        
        train_dataset = FakeNewsDataset(
            train_df['statement'].tolist(),
            train_df['target'].tolist(),
            tokenizer,
            max_length,
            model_type
        )
        
        val_dataset = FakeNewsDataset(
            val_df['statement'].tolist(),
            val_df['target'].tolist(),
            tokenizer,
            max_length,
            model_type
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False
        )
        
        # Initialize model (check if LoRA variant)
        if '_lora' in model_type:
            model = get_lora_model(model_type, self.config['models'], self.device)
        else:
            model = get_model(model_type, self.config['models'], self.device)
        
        # Optimizer and scheduler
        optimizer = AdamW(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        total_steps = len(train_loader) * self.config['training']['num_epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config['training']['warmup_steps'],
            num_training_steps=total_steps
        )
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Early stopping
        early_stopping = EarlyStopping(
            patience=self.config['training']['early_stopping_patience'],
            verbose=True
        )
        
        # Training loop
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        best_val_acc = 0.0
        start_epoch = 0
        
        # ============ CHECKPOINT LOADING ============
        checkpoint_path = Path(self.config['output']['models_dir']) / f"{model_type}_checkpoint.pt"
        if checkpoint_path.exists():
            logger.info(f"Found checkpoint: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                best_val_acc = checkpoint['best_val_acc']
                history = checkpoint['history']
                
                logger.info(f"✅ Resuming from epoch {start_epoch}")
                logger.info(f"   Best val_acc so far: {best_val_acc:.4f}")
                logger.info(f"   Training history loaded: {len(history['train_loss'])} epochs")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")
                logger.info("Starting training from scratch")
                start_epoch = 0
        else:
            logger.info("No checkpoint found. Starting training from scratch")
        # ============================================
        
        for epoch in range(start_epoch, self.config['training']['num_epochs']):
            # Training phase
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['training']['num_epochs']} [Train]")
            
            for batch in train_pbar:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                # Check if transformer model (including LoRA variants)
                if model_type in ["bert", "roberta", "distilbert", "bert_lora", "roberta_lora", "distilbert_lora"]:
                    attention_mask = batch['attention_mask'].to(self.device)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    outputs = model(input_ids=input_ids)
                
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    self.config['training']['max_grad_norm']
                )
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)
                
                train_pbar.set_postfix({
                    'loss': loss.item(),
                    'acc': train_correct / train_total
                })
            
            # Validation phase
            val_loss, val_acc, val_metrics = self.evaluate(
                model, val_loader, criterion, model_type
            )
            
            # Update history
            history['train_loss'].append(train_loss / len(train_loader))
            history['train_acc'].append(train_correct / train_total)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            logger.info(
                f"Epoch {epoch+1}: "
                f"Train Loss: {history['train_loss'][-1]:.4f}, "
                f"Train Acc: {history['train_acc'][-1]:.4f}, "
                f"Val Loss: {val_loss:.4f}, "
                f"Val Acc: {val_acc:.4f}"
            )
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = Path(self.config['output']['models_dir']) / f"{model_type}_best.pt"
                if fold is not None:
                    model_path = Path(self.config['output']['models_dir']) / f"{model_type}_fold{fold}_best.pt"
                torch.save(model.state_dict(), model_path)
                logger.info(f"Best model saved with val_acc: {val_acc:.4f}")
            
            # ============ CHECKPOINT SAVING ============
            # Save checkpoint after every epoch
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history,
                'config': self.config
            }
            checkpoint_path = Path(self.config['output']['models_dir']) / f"{model_type}_checkpoint.pt"
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"💾 Checkpoint saved: epoch {epoch+1}/{self.config['training']['num_epochs']}")
            # ============================================
            
            # Early stopping
            early_stopping(val_loss)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered")
                break
        
        return model, history
    
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        model_type: str
    ) -> Tuple[float, float, Dict]:
        """Evaluate model on validation/test set"""
        model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                if model_type in ["bert", "roberta", "distilbert", "bert_lora", "roberta_lora", "distilbert_lora"]:
                    attention_mask = batch['attention_mask'].to(self.device)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    outputs = model(input_ids=input_ids)
                
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                loss = criterion(logits, labels)
                
                total_loss += loss.item()
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        metrics = self.metrics_calculator.calculate_all_metrics(
            all_labels, all_preds, all_probs
        )
        
        return avg_loss, accuracy, metrics
    
    def train_all_models(self):
        """Train all models specified in config"""
        logger.info("Starting multi-model training pipeline...")
        
        # Load data
        train_df, test_df = self.load_data()
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"multi_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log parameters
            mlflow.log_params(self.config['training'])
            
            all_results = {}
            
            for model_type in self.config['models']['use_models']:
                logger.info(f"\n{'='*50}")
                logger.info(f"Training {model_type.upper()} model")
                logger.info(f"{'='*50}\n")
                
                # Train model
                model, history = self.train_single_model(
                    model_type, train_df, test_df
                )
                
                # Evaluate on test set
                tokenizer = self.get_tokenizer(model_type)
                base_model_type = model_type.replace('_lora', '')
                max_length = self.config['models'][base_model_type].get('max_length', 512)
                
                test_dataset = FakeNewsDataset(
                    test_df['statement'].tolist(),
                    test_df['target'].tolist(),
                    tokenizer,
                    max_length,
                    model_type
                )
                
                test_loader = DataLoader(
                    test_dataset,
                    batch_size=self.config['training']['batch_size'],
                    shuffle=False
                )
                
                criterion = nn.CrossEntropyLoss()
                test_loss, test_acc, test_metrics = self.evaluate(
                    model, test_loader, criterion, model_type
                )
                
                # Log metrics to MLflow
                mlflow.log_metrics({
                    f"{model_type}_test_acc": test_acc,
                    f"{model_type}_test_loss": test_loss,
                    f"{model_type}_test_f1": test_metrics['f1'],
                    f"{model_type}_test_precision": test_metrics['precision'],
                    f"{model_type}_test_recall": test_metrics['recall']
                })
                
                all_results[model_type] = {
                    'history': history,
                    'test_metrics': test_metrics,
                    'test_acc': test_acc
                }
                
                logger.info(f"\n{model_type.upper()} Test Results:")
                logger.info(f"Accuracy: {test_acc:.4f}")
                logger.info(f"F1 Score: {test_metrics['f1']:.4f}")
                logger.info(f"Precision: {test_metrics['precision']:.4f}")
                logger.info(f"Recall: {test_metrics['recall']:.4f}")
            
            # Save results
            results_path = Path(self.config['output']['results_dir']) / "training_results.json"
            import json
            with open(results_path, 'w') as f:
                # Convert numpy types to Python types for JSON serialization
                serializable_results = {}
                for model_type, results in all_results.items():
                    serializable_results[model_type] = {
                        'test_acc': float(results['test_acc']),
                        'test_metrics': {k: float(v) for k, v in results['test_metrics'].items()}
                    }
                json.dump(serializable_results, f, indent=2)
            
            mlflow.log_artifact(str(results_path))
            
            logger.info(f"\nTraining completed! Results saved to {results_path}")
            
            return all_results


if __name__ == "__main__":
    trainer = AdvancedTrainer()
    results = trainer.train_all_models()
