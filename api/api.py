"""
FastAPI REST API for Fake News Detection
Production-Ready Inference Server
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import torch
import yaml
import logging
from datetime import datetime

from src.models.transformer_models import get_model
from src.models.simple_lstm import SimpleBiLSTM
from transformers import BertTokenizer, RobertaTokenizer, DistilBertTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="MTech-Level Fake News Detection System with Multi-Model Ensemble",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class PredictionRequest(BaseModel):
    text: str = Field(..., description="News text to classify", min_length=10)
    model_type: Optional[str] = Field("bert", description="Model to use (bert, roberta, distilbert, ensemble)")
    return_explanation: bool = Field(False, description="Whether to return explanation")


class PredictionResponse(BaseModel):
    text: str
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    model_used: str
    timestamp: str
    explanation: Optional[Dict] = None


class BatchPredictionRequest(BaseModel):
    texts: List[str] = Field(..., description="List of news texts to classify")
    model_type: Optional[str] = Field("bert", description="Model to use")


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    timestamp: str


# Global variables for models
models = {}
tokenizers = {}
config = {}
device = None


@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global models, tokenizers, config, device
    
    logger.info("Loading models...")
    
    # Load config
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load models
    models_to_load = config['models']['use_models']
    
    for model_type in models_to_load:
        try:
            # Load tokenizer
            if model_type == "bert":
                tokenizers[model_type] = BertTokenizer.from_pretrained(
                    config['models']['bert']['model_name']
                )
            elif model_type == "roberta":
                tokenizers[model_type] = RobertaTokenizer.from_pretrained(
                    config['models']['roberta']['model_name']
                )
            elif model_type == "distilbert":
                tokenizers[model_type] = DistilBertTokenizer.from_pretrained(
                    config['models']['distilbert']['model_name']
                )
            elif model_type == "lstm":
                # Load vocabulary for LSTM
                import pickle
                vocab_path = Path(config['output']['models_dir']) / "vocab.pkl"
                if vocab_path.exists():
                    with open(vocab_path, 'rb') as f:
                        tokenizers[model_type] = pickle.load(f)
                else:
                    logger.warning(f"Vocabulary file not found: {vocab_path}")
                    continue
            
            # Load model
            if model_type == "lstm":
                # Use SimpleBiLSTM for the actually trained model
                model = SimpleBiLSTM()
            else:
                model = get_model(model_type, config['models'], device)
            
            model_path = Path(config['output']['models_dir']) / f"{model_type}_best.pt"
            
            if model_path.exists():
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.eval()
                model = model.to(device)
                models[model_type] = model
                logger.info(f"Loaded {model_type} model successfully")
            else:
                logger.warning(f"Model file not found: {model_path}")
        
        except Exception as e:
            logger.error(f"Error loading {model_type} model: {e}")
    
    logger.info(f"Loaded {len(models)} models: {list(models.keys())}")


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        models_loaded=list(models.keys()),
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict whether a news text is fake or real
    
    Args:
        request: Prediction request with text and model type
        
    Returns:
        Prediction response with label, confidence, and probabilities
    """
    try:
        model_type = request.model_type.lower()
        
        if model_type not in models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model_type}' not available. Available models: {list(models.keys())}"
            )
        
        # Get model and tokenizer
        model = models[model_type]
        tokenizer = tokenizers[model_type]
        
        # Tokenize input based on model type
        if model_type == "lstm":
            # LSTM tokenization (vocabulary is a dict)
            tokens = request.text.lower().split()
            max_length = 128
            indexed = [tokenizer.get(t, 0) for t in tokens]
            
            # Pad or truncate
            if len(indexed) < max_length:
                indexed += [0] * (max_length - len(indexed))
            else:
                indexed = indexed[:max_length]
            
            input_ids = torch.LongTensor([indexed]).to(device)
            
            # Make prediction
            with torch.no_grad():
                outputs = model(input_ids=input_ids)
        else:
            # Transformer tokenization
            encoding = tokenizer.encode_plus(
                request.text,
                add_special_tokens=True,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            
            # Make prediction
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_attention=request.return_explanation
                )
        
        logits = outputs['logits'] if isinstance(outputs, dict) else outputs
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        predicted_class = int(probs.argmax())
        
        class_names = ["Fake", "Real"]
        
        response = PredictionResponse(
            text=request.text,
            prediction=class_names[predicted_class],
            confidence=float(probs[predicted_class]),
            probabilities={
                "Fake": float(probs[0]),
                "Real": float(probs[1])
            },
            model_used=model_type,
            timestamp=datetime.now().isoformat()
        )
        
        # Add explanation if requested (only for transformers)
        if request.return_explanation and model_type != "lstm" and 'attentions' in outputs:
            # Extract attention weights (simplified)
            attention = outputs['attentions'][-1][0, 0].cpu().numpy()
            tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
            
            # Get top attended tokens
            top_indices = attention.argsort()[-10:][::-1]
            top_tokens = [(tokens[i], float(attention[i])) for i in top_indices]
            
            response.explanation = {
                "top_attended_tokens": top_tokens,
                "method": "attention_weights"
            }
        
        return response
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction for multiple texts
    
    Args:
        request: Batch prediction request
        
    Returns:
        List of predictions
    """
    try:
        results = []
        
        for text in request.texts:
            pred_request = PredictionRequest(
                text=text,
                model_type=request.model_type
            )
            result = await predict(pred_request)
            results.append(result)
        
        return {
            "predictions": results,
            "total": len(results),
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "available_models": list(models.keys()),
        "total": len(models)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host=config.get('api', {}).get('host', '0.0.0.0'),
        port=config.get('api', {}).get('port', 8000),
        reload=config.get('api', {}).get('reload', True)
    )
