# import torch
# import torch.nn as nn
# import torch.optim as optim
# import pandas as pd
# from torch.utils.data import Dataset, DataLoader
# from collections import Counter
# import pickle
# from pathlib import Path

# # --- 1. Dataset & Vocabulary Handling ---
# class FakeNewsLSTMDataset(Dataset):
#     def __init__(self, texts, labels, word_to_idx, max_len=100):
#         # Ensure texts is a list/array to avoid indexing issues
#         self.texts = list(texts)
#         self.labels = labels
#         self.word_to_idx = word_to_idx
#         self.max_len = max_len

#     def __len__(self):
#         return len(self.texts)

#     def __getitem__(self, idx):
#         tokens = str(self.texts[idx]).lower().split()
#         indexed = [self.word_to_idx.get(t, 0) for t in tokens]
        
#         if len(indexed) < self.max_len:
#             indexed += [0] * (self.max_len - len(indexed))
#         else:
#             indexed = indexed[:self.max_len]
            
#         return torch.LongTensor(indexed), torch.tensor(self.labels[idx], dtype=torch.float32)

# def build_vocab(texts, max_vocab=10000):
#     all_tokens = " ".join(texts.astype(str)).lower().split()
#     counts = Counter(all_tokens)
#     vocab = {word: i+1 for i, (word, _) in enumerate(counts.most_common(max_vocab))}
#     vocab["<PAD>"] = 0
#     return vocab

# # --- 2. LSTM Model Architecture ---
# class BiLSTM(nn.Module):
#     def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
#         super(BiLSTM, self).__init__()
#         self.embedding = nn.Embedding(vocab_size, embed_dim)
#         self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
#         self.fc = nn.Linear(hidden_dim * 2, output_dim)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         embedded = self.embedding(x)
#         out, (hidden, cell) = self.lstm(embedded)
#         # Concatenate the final forward and backward hidden states
#         cat_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
#         return self.sigmoid(self.fc(cat_hidden))

# # --- 3. Main Training Script ---
# if __name__ == "__main__":
#     # Ensure folder exists
#     Path("models").mkdir(parents=True, exist_ok=True)

#     # Load Data
#     train_df = pd.read_csv("data/processed/train_clean.csv")
#     test_df = pd.read_csv("data/processed/test_clean.csv")

#     # Clean text columns
#     train_df['statement'] = train_df['statement'].fillna("")
#     test_df['statement'] = test_df['statement'].fillna("")

#     # --- FIX: ROBUST LABEL MAPPING ---
#     binary_map = {
#         'true': 1.0, 'mostly-true': 1.0, 'half-true': 1.0, 
#         'false': 0.0, 'barely-true': 0.0, 'pants-on-fire': 0.0
#     }
    
#     # Normalize strings (lowercase and remove spaces) to match keys exactly
#     train_df['label'] = train_df['label'].astype(str).str.lower().str.strip()
#     test_df['label'] = test_df['label'].astype(str).str.lower().str.strip()

#     # Create numeric column and drop rows that didn't match the map
#     train_df['target'] = train_df['label'].map(binary_map)
#     test_df['target'] = test_df['label'].map(binary_map)

#     # Check for unmapped labels
#     if train_df['target'].isnull().any():
#         print(f"Warning: Dropping {train_df['target'].isnull().sum()} rows with unknown labels.")
#         train_df = train_df.dropna(subset=['target'])
    
#     if test_df['target'].isnull().any():
#         test_df = test_df.dropna(subset=['target'])

#     train_labels = train_df['target'].values
#     test_labels = test_df['target'].values

#     # Build and Save Vocab
#     vocab = build_vocab(train_df['statement'])
#     with open("models/vocab.pkl", "wb") as f:
#         pickle.dump(vocab, f)

#     # Dataloaders
#     train_ds = FakeNewsLSTMDataset(train_df['statement'], train_labels, vocab)
#     test_ds = FakeNewsLSTMDataset(test_df['statement'], test_labels, vocab)
#     train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

#     # Initialize Model
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = BiLSTM(len(vocab), 100, 128, 1).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=0.001)
#     criterion = nn.BCELoss()

#     # Training Loop
#     print(f"Training on {device} with {len(train_labels)} samples...")
#     for epoch in range(5):
#         model.train()
#         total_loss = 0
#         for texts, labels in train_loader:
#             texts, labels = texts.to(device), labels.to(device)
            
#             optimizer.zero_grad()
#             outputs = model(texts).squeeze()
            
#             # Ensure target shape matches output shape
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()
        
#         print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

#     # Save Model
#     torch.save(model.state_dict(), "models/lstm_model.pt")
#     print("Model and Vocab saved successfully.")
    
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import pickle
from pathlib import Path

# --- Dataset Class ---
class FakeNewsLSTMDataset(Dataset):
    def __init__(self, texts, labels, word_to_idx, max_len=100):
        self.texts = list(texts)
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = str(self.texts[idx]).lower().split()
        indexed = [self.word_to_idx.get(t, 0) for t in tokens]
        if len(indexed) < self.max_len:
            indexed += [0] * (self.max_len - len(indexed))
        else:
            indexed = indexed[:self.max_len]
        return torch.LongTensor(indexed), torch.tensor(self.labels[idx], dtype=torch.float32)

def build_vocab(texts, max_vocab=10000):
    all_tokens = " ".join(texts.astype(str)).lower().split()
    counts = Counter(all_tokens)
    vocab = {word: i+1 for i, (word, _) in enumerate(counts.most_common(max_vocab))}
    vocab["<PAD>"] = 0
    return vocab

# --- BiLSTM Model ---
class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(BiLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        cat_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        return self.sigmoid(self.fc(cat_hidden))

if __name__ == "__main__":
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("output1").mkdir(parents=True, exist_ok=True)

    # Load and map labels
    train_df = pd.read_csv("data/processed/train_clean.csv")
    binary_map = {'true': 1.0, 'mostly-true': 1.0, 'half-true': 1.0, 'real': 1.0,
                  'false': 0.0, 'barely-true': 0.0, 'pants-on-fire': 0.0, 'fake': 0.0}
    train_df['target'] = train_df['label'].astype(str).str.lower().str.strip().map(binary_map)
    train_df = train_df.dropna(subset=['target'])

    vocab = build_vocab(train_df['statement'])
    with open("models/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    train_ds = FakeNewsLSTMDataset(train_df['statement'], train_df['target'].values, vocab)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTM(len(vocab), 100, 128, 1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    history = []
    final_acc = 0.0

    print(f"Training on {device}...")
    for epoch in range(5):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for texts, labels in train_loader:
            texts, labels = texts.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(texts).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        epoch_acc = (correct / total) * 100
        final_acc = epoch_acc # Track the latest accuracy
        history.append({'epoch': epoch+1, 'loss': total_loss/len(train_loader), 'accuracy': epoch_acc})
        print(f"Epoch {epoch+1}: Loss {total_loss/len(train_loader):.4f}, Acc {epoch_acc:.2f}%")

    # Save outputs
    pd.DataFrame(history).to_csv("output1/training_history.csv", index=False)
    torch.save(model.state_dict(), "models/lstm_model.pt")
    
    # NEW: Print Total Project Accuracy at the end
    print("\n" + "="*40)
    print(f"TOTAL ACCURACY OF THE PROJECT = {final_acc:.2f}%")
    print("="*40)