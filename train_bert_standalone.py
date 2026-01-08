"""
Standalone BERT Full Fine-Tuning Script
Train BERT independently in parallel with other models
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime

print("="*60)
print("BERT Full Fine-Tuning - Standalone Trainer")
print("="*60)

# Configuration
CONFIG = {
    'model_name': 'bert-base-uncased',
    'max_length': 512,
    'batch_size': 16,
    'num_epochs': 10,
    'learning_rate': 2e-5,
    'weight_decay': 0.01,
    'warmup_steps': 500,
    'max_grad_norm': 1.0,
}

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Dataset
class BERTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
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

# Model
class BERTClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_labels=2):
        super(BERTClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return {'logits': logits}

# Load data
print("\n" + "="*60)
print("Loading Data...")
print("="*60)

train_df = pd.read_csv('data/processed/train_clean.csv')
test_df = pd.read_csv('data/processed/test_clean.csv')

# Binary mapping
binary_map = {
    'true': 1, 'mostly-true': 1, 'half-true': 1, 'real': 1,
    'false': 0, 'barely-true': 0, 'pants-on-fire': 0, 'fake': 0
}

train_df['target'] = train_df['label'].astype(str).str.lower().str.strip().map(binary_map)
test_df['target'] = test_df['label'].astype(str).str.lower().str.strip().map(binary_map)

train_df = train_df.dropna(subset=['target'])
test_df = test_df.dropna(subset=['target'])

print(f"Train size: {len(train_df)}")
print(f"Test size: {len(test_df)}")

# Tokenizer
print("\nLoading BERT tokenizer...")
tokenizer = BertTokenizer.from_pretrained(CONFIG['model_name'])

# Datasets
train_dataset = BERTDataset(
    train_df['statement'].tolist(),
    train_df['target'].tolist(),
    tokenizer,
    CONFIG['max_length']
)

test_dataset = BERTDataset(
    test_df['statement'].tolist(),
    test_df['target'].tolist(),
    tokenizer,
    CONFIG['max_length']
)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

# Model
print("\nInitializing BERT model...")
model = BERTClassifier(CONFIG['model_name']).to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Optimizer & Scheduler
optimizer = AdamW(
    model.parameters(),
    lr=CONFIG['learning_rate'],
    weight_decay=CONFIG['weight_decay']
)

total_steps = len(train_loader) * CONFIG['num_epochs']
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=CONFIG['warmup_steps'],
    num_training_steps=total_steps
)

criterion = nn.CrossEntropyLoss()

# Training
print("\n" + "="*60)
print("Starting Training...")
print("="*60)

history = {
    'train_loss': [],
    'train_acc': [],
    'test_loss': [],
    'test_acc': []
}

best_test_acc = 0.0

for epoch in range(CONFIG['num_epochs']):
    # Training
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']} [Train]")
    
    for batch in train_pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs['logits']
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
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
    
    # Evaluation
    model.eval()
    test_loss = 0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']} [Test]"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            loss = criterion(logits, labels)
            
            test_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)
    
    # Calculate metrics
    train_acc = train_correct / train_total
    test_acc = test_correct / test_total
    avg_train_loss = train_loss / len(train_loader)
    avg_test_loss = test_loss / len(test_loader)
    
    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(avg_test_loss)
    history['test_acc'].append(test_acc)
    
    print(f"\nEpoch {epoch+1} Results:")
    print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    # Save best model
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        Path("models").mkdir(exist_ok=True)
        torch.save(model.state_dict(), "models/bert_standalone_best.pt")
        print(f"  ✓ Best model saved! (Test Acc: {test_acc:.4f})")

# Save results
print("\n" + "="*60)
print("Training Complete!")
print("="*60)

results = {
    'model': 'BERT-base-uncased',
    'best_test_accuracy': float(best_test_acc),
    'final_train_accuracy': float(history['train_acc'][-1]),
    'config': CONFIG,
    'history': {k: [float(v) for v in vals] for k, vals in history.items()},
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

Path("results").mkdir(exist_ok=True)
with open('results/bert_standalone_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nBest Test Accuracy: {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
print(f"Model saved: models/bert_standalone_best.pt")
print(f"Results saved: results/bert_standalone_results.json")
print("\n" + "="*60)
