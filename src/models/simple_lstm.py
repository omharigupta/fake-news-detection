"""
Simple LSTM Model - Matches the trained model architecture
This is the original architecture that was actually trained
"""

import torch
import torch.nn as nn

class SimpleBiLSTM(nn.Module):
    """
    Simple BiLSTM - matches the actually trained model
    """
    
    def __init__(
        self,
        vocab_size: int = 10001,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_labels: int = 1,  # Binary classification with sigmoid
        dropout: float = 0.5
    ):
        super(SimpleBiLSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)
        
    def forward(self, input_ids: torch.Tensor):
        # Embedding
        embedded = self.embedding(input_ids)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Use final hidden state
        # Concatenate forward and backward
        hidden_concat = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        
        # Classification
        x = self.dropout(hidden_concat)
        output = self.fc(x)  # Shape: (batch, 1)
        
        # Convert single output to 2-class logits for compatibility
        # output is probability of class 1 (real)
        # Create logits: [prob_fake, prob_real]
        prob_real = torch.sigmoid(output)
        prob_fake = 1 - prob_real
        logits = torch.cat([prob_fake, prob_real], dim=1)
        
        return {"logits": logits}

if __name__ == "__main__":
    # Test loading the model
    model = SimpleBiLSTM()
    state_dict = torch.load("models/models/lstm_model.pt", map_location='cpu')
    model.load_state_dict(state_dict)
    print("✅ Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
