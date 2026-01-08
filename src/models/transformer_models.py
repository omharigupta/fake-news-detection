"""
Advanced Transformer-based Models for Fake News Detection
MTech-Level Implementation with Multi-Model Architecture
"""

import torch
import torch.nn as nn
from transformers import (
    BertModel, BertTokenizer,
    RobertaModel, RobertaTokenizer,
    DistilBertModel, DistilBertTokenizer,
    AutoModel, AutoTokenizer
)
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class BERTClassifier(nn.Module):
    """
    BERT-based classifier with custom classification head
    Includes dropout and layer normalization for better generalization
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        hidden_dropout_prob: float = 0.1,
        freeze_bert: bool = False
    ):
        super(BERTClassifier, self).__init__()
        
        self.bert = BertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        
        # Freeze BERT parameters if specified (for faster training)
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Classification head
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional attention weight extraction
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            token_type_ids: Token type IDs (optional)
            return_attention: Whether to return attention weights for visualization
            
        Returns:
            Dictionary containing logits and optionally attention weights
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=return_attention
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        
        # Apply dropout and layer normalization
        pooled_output = self.dropout(pooled_output)
        pooled_output = self.layer_norm(pooled_output)
        
        # Classification
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


class RoBERTaClassifier(nn.Module):
    """
    RoBERTa-based classifier
    RoBERTa is optimized BERT with better pretraining
    """
    
    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        hidden_dropout_prob: float = 0.1,
        freeze_roberta: bool = False
    ):
        super(RoBERTaClassifier, self).__init__()
        
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.hidden_size = self.roberta.config.hidden_size
        
        if freeze_roberta:
            for param in self.roberta.parameters():
                param.requires_grad = False
        
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=return_attention
        )
        
        # RoBERTa uses <s> token (similar to [CLS])
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        pooled_output = self.dropout(pooled_output)
        pooled_output = self.layer_norm(pooled_output)
        
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


class DistilBERTClassifier(nn.Module):
    """
    DistilBERT-based classifier
    Lighter and faster version of BERT (40% smaller, 60% faster)
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1
    ):
        super(DistilBERTClassifier, self).__init__()
        
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        self.hidden_size = self.distilbert.config.hidden_size
        
        self.pre_classifier = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        self.relu = nn.ReLU()
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=return_attention
        )
        
        # Use [CLS] token
        hidden_state = outputs.last_hidden_state[:, 0, :]
        
        # Pre-classifier with activation
        pooled_output = self.pre_classifier(hidden_state)
        pooled_output = self.relu(pooled_output)
        pooled_output = self.dropout(pooled_output)
        
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


class AdvancedBiLSTM(nn.Module):
    """
    Enhanced BiLSTM with attention mechanism
    Improved version of the original LSTM model
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_labels: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True
    ):
        super(AdvancedBiLSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.use_attention = use_attention
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        if use_attention:
            self.attention = nn.Linear(lstm_output_dim, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_output_dim, lstm_output_dim // 2)
        self.fc2 = nn.Linear(lstm_output_dim // 2, num_labels)
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(lstm_output_dim)
        
    def attention_mechanism(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Attention mechanism to focus on important parts of the sequence
        
        Returns:
            context_vector: Weighted sum of LSTM outputs
            attention_weights: Attention weights for visualization
        """
        # Calculate attention scores
        attention_scores = self.attention(lstm_output)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (batch, seq_len, 1)
        
        # Apply attention weights
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)  # (batch, hidden_dim)
        
        return context_vector, attention_weights.squeeze(-1)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        
        # Embedding
        embedded = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)  # (batch, seq_len, hidden_dim*2)
        
        # Apply attention or use final hidden state
        if self.use_attention:
            context_vector, attention_weights = self.attention_mechanism(lstm_out)
        else:
            # Concatenate final forward and backward hidden states
            context_vector = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
            attention_weights = None
        
        # Layer normalization
        context_vector = self.layer_norm(context_vector)
        
        # Classification layers
        x = self.dropout(context_vector)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        
        result = {"logits": logits}
        
        if return_attention and self.use_attention and attention_weights is not None:
            result["attentions"] = attention_weights
            
        return result


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for improved performance
    Combines predictions from BERT, RoBERTa, DistilBERT, and BiLSTM
    """
    
    def __init__(
        self,
        models: Dict[str, nn.Module],
        weights: Optional[Dict[str, float]] = None,
        method: str = "weighted_average"
    ):
        super(EnsembleModel, self).__init__()
        
        self.models = nn.ModuleDict(models)
        self.method = method
        
        # Set equal weights if not provided
        if weights is None:
            weights = {name: 1.0 / len(models) for name in models.keys()}
        
        self.weights = weights
        
        # Normalize weights to sum to 1
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}
        
        logger.info(f"Ensemble initialized with {len(models)} models")
        logger.info(f"Weights: {self.weights}")
        
    def forward(self, inputs: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Forward pass through ensemble
        
        Args:
            inputs: Dictionary mapping model names to their inputs
            
        Returns:
            Combined logits from all models
        """
        predictions = []
        
        for name, model in self.models.items():
            model_input = inputs.get(name, inputs.get("default", {}))
            output = model(**model_input)
            logits = output["logits"] if isinstance(output, dict) else output
            
            # Apply weight
            weighted_logits = logits * self.weights[name]
            predictions.append(weighted_logits)
        
        if self.method == "weighted_average":
            # Weighted average of logits
            ensemble_logits = torch.stack(predictions).sum(dim=0)
        elif self.method == "voting":
            # Majority voting
            ensemble_logits = torch.stack(predictions).mean(dim=0)
        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")
        
        return ensemble_logits


def get_model(
    model_type: str,
    config: Dict,
    device: torch.device
) -> nn.Module:
    """
    Factory function to create models based on type
    
    Args:
        model_type: Type of model (bert, roberta, distilbert, lstm)
        config: Model configuration
        device: Device to load model on
        
    Returns:
        Initialized model
    """
    model_type = model_type.lower()
    
    # Get model config and remove max_length (it's for tokenization, not model init)
    model_config = config.get(model_type, {}).copy()
    model_config.pop('max_length', None)  # Remove max_length if present
    
    if model_type == "bert":
        model = BERTClassifier(**model_config)
    elif model_type == "roberta":
        model = RoBERTaClassifier(**model_config)
    elif model_type == "distilbert":
        model = DistilBERTClassifier(**model_config)
    elif model_type == "lstm":
        model = AdvancedBiLSTM(**model_config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(device)
    logger.info(f"Loaded {model_type} model on {device}")
    
    return model
