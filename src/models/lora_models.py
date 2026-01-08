"""
LoRA-Enhanced Transformer Models for Fake News Detection
Parameter-Efficient Fine-Tuning using Low-Rank Adaptation
"""

import torch
import torch.nn as nn
from transformers import (
    BertModel, BertTokenizer,
    RobertaModel, RobertaTokenizer,
    DistilBertModel, DistilBertTokenizer
)
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class LoRABERTClassifier(nn.Module):
    """
    BERT with LoRA adapters for parameter-efficient fine-tuning
    Only trains ~0.5M parameters instead of 110M!
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        hidden_dropout_prob: float = 0.1
    ):
        super(LoRABERTClassifier, self).__init__()
        
        # Load pre-trained BERT
        self.bert = BertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,  # Rank of low-rank matrices
            lora_alpha=lora_alpha,  # Scaling factor
            lora_dropout=lora_dropout,
            target_modules=["query", "value"],  # Apply LoRA to attention layers
            bias="none"
        )
        
        # Apply LoRA to BERT
        self.bert = get_peft_model(self.bert, lora_config)
        
        # Print trainable parameters
        self.bert.print_trainable_parameters()
        
        # Classification head (always trainable)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
        logger.info(f"LoRA BERT initialized with r={lora_r}, alpha={lora_alpha}")
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        **kwargs  # Catch any extra kwargs like 'labels' and ignore them
    ) -> Dict[str, torch.Tensor]:
        
        # Debug: Check if labels is in kwargs
        if 'labels' in kwargs:
            logger.warning(f"Ignoring 'labels' parameter in forward pass: {kwargs.keys()}")
        
        # Only pass the parameters BERT expects
        bert_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'output_attentions': return_attention
        }
        
        if token_type_ids is not None:
            bert_inputs['token_type_ids'] = token_type_ids
        
        # Debug: Verify bert_inputs doesn't have labels
        if 'labels' in bert_inputs:
            logger.error("ERROR: labels found in bert_inputs!")
            del bert_inputs['labels']
        
        logger.debug(f"Calling BERT with keys: {bert_inputs.keys()}")
        outputs = self.bert(**bert_inputs)
        
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        pooled_output = self.layer_norm(pooled_output)
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


class LoRARoBERTaClassifier(nn.Module):
    """
    RoBERTa with LoRA adapters
    """
    
    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        hidden_dropout_prob: float = 0.1
    ):
        super(LoRARoBERTaClassifier, self).__init__()
        
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.hidden_size = self.roberta.config.hidden_size
        
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "value"],
            bias="none"
        )
        
        self.roberta = get_peft_model(self.roberta, lora_config)
        self.roberta.print_trainable_parameters()
        
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
        logger.info(f"LoRA RoBERTa initialized with r={lora_r}, alpha={lora_alpha}")
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
        **kwargs  # Catch any extra kwargs
    ) -> Dict[str, torch.Tensor]:
        
        roberta_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'output_attentions': return_attention
        }
        
        outputs = self.roberta(**roberta_inputs)
        
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        pooled_output = self.layer_norm(pooled_output)
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


class LoRADistilBERTClassifier(nn.Module):
    """
    DistilBERT with LoRA adapters
    Smallest and fastest option
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        dropout: float = 0.1
    ):
        super(LoRADistilBERTClassifier, self).__init__()
        
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        self.hidden_size = self.distilbert.config.hidden_size
        
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_lin", "v_lin"],  # DistilBERT uses different names
            bias="none"
        )
        
        self.distilbert = get_peft_model(self.distilbert, lora_config)
        self.distilbert.print_trainable_parameters()
        
        self.pre_classifier = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        self.relu = nn.ReLU()
        
        logger.info(f"LoRA DistilBERT initialized with r={lora_r}, alpha={lora_alpha}")
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
        **kwargs  # Catch any extra kwargs
    ) -> Dict[str, torch.Tensor]:
        
        distilbert_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'output_attentions': return_attention
        }
        
        outputs = self.distilbert(**distilbert_inputs)
        
        hidden_state = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.pre_classifier(hidden_state)
        pooled_output = self.relu(pooled_output)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        result = {"logits": logits}
        if return_attention:
            result["attentions"] = outputs.attentions
            
        return result


def get_lora_model(
    model_type: str,
    config: Dict,
    device: torch.device
) -> nn.Module:
    """
    Factory function to create LoRA models
    
    Args:
        model_type: Type of model (bert_lora, roberta_lora, distilbert_lora)
        config: Model configuration
        device: Device to load model on
        
    Returns:
        Initialized LoRA model
    """
    model_type = model_type.lower()
    
    # Get model config and remove max_length
    model_config = config.get(model_type.replace('_lora', ''), {}).copy()
    model_config.pop('max_length', None)
    
    # Add LoRA-specific parameters if not present
    if 'lora_r' not in model_config:
        model_config['lora_r'] = 8
    if 'lora_alpha' not in model_config:
        model_config['lora_alpha'] = 16
    if 'lora_dropout' not in model_config:
        model_config['lora_dropout'] = 0.1
    
    if model_type == "bert_lora":
        model = LoRABERTClassifier(**model_config)
    elif model_type == "roberta_lora":
        model = LoRARoBERTaClassifier(**model_config)
    elif model_type == "distilbert_lora":
        model = LoRADistilBERTClassifier(**model_config)
    else:
        raise ValueError(f"Unknown LoRA model type: {model_type}")
    
    model = model.to(device)
    logger.info(f"Loaded {model_type} model on {device}")
    
    return model
