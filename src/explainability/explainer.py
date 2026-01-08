"""
Explainable AI Module for Fake News Detection
Implements LIME, SHAP, and Attention Visualization
MTech-Level Research Component
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Callable, Optional
import shap
from lime.lime_text import LimeTextExplainer
import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


class ModelExplainer:
    """
    Comprehensive explainability suite for fake news detection models
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: torch.device,
        class_names: List[str] = ["Fake", "Real"]
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.class_names = class_names
        self.model.eval()
        
        # Initialize LIME
        self.lime_explainer = LimeTextExplainer(class_names=class_names)
        
        logger.info("ModelExplainer initialized")
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Prediction function for LIME
        
        Args:
            texts: List of text samples
            
        Returns:
            Probability array of shape (n_samples, n_classes)
        """
        self.model.eval()
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                if hasattr(self.tokenizer, 'encode_plus'):
                    # Transformer tokenizer
                    encoding = self.tokenizer.encode_plus(
                        text,
                        add_special_tokens=True,
                        max_length=512,
                        padding='max_length',
                        truncation=True,
                        return_tensors='pt'
                    )
                    input_ids = encoding['input_ids'].to(self.device)
                    attention_mask = encoding['attention_mask'].to(self.device)
                    
                    # Forward pass
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                else:
                    # LSTM tokenizer (word-to-idx)
                    tokens = text.lower().split()
                    indexed = [self.tokenizer.get(t, 0) for t in tokens]
                    
                    # Pad or truncate
                    max_len = 128
                    if len(indexed) < max_len:
                        indexed += [0] * (max_len - len(indexed))
                    else:
                        indexed = indexed[:max_len]
                    
                    input_ids = torch.LongTensor([indexed]).to(self.device)
                    outputs = self.model(input_ids=input_ids)
                
                # Get logits
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                probabilities.append(probs)
        
        return np.array(probabilities)
    
    def explain_with_lime(
        self,
        text: str,
        num_features: int = 10,
        num_samples: int = 1000
    ) -> Tuple[object, Dict]:
        """
        Generate LIME explanation for a single text
        
        Args:
            text: Input text to explain
            num_features: Number of features to show
            num_samples: Number of samples for LIME
            
        Returns:
            LIME explanation object and interpretation dict
        """
        logger.info(f"Generating LIME explanation for text: {text[:50]}...")
        
        # Get explanation
        exp = self.lime_explainer.explain_instance(
            text,
            self.predict_proba,
            num_features=num_features,
            num_samples=num_samples
        )
        
        # Get prediction
        probs = self.predict_proba([text])[0]
        predicted_class = np.argmax(probs)
        
        # Extract feature importance
        feature_importance = dict(exp.as_list())
        
        interpretation = {
            'text': text,
            'predicted_class': self.class_names[predicted_class],
            'confidence': float(probs[predicted_class]),
            'probabilities': {
                self.class_names[i]: float(probs[i]) 
                for i in range(len(self.class_names))
            },
            'feature_importance': feature_importance
        }
        
        return exp, interpretation
    
    def visualize_lime(
        self,
        explanation,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Visualize LIME explanation
        
        Args:
            explanation: LIME explanation object
            save_path: Path to save visualization
            show: Whether to display the plot
        """
        fig = explanation.as_pyplot_figure()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"LIME visualization saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def explain_with_shap(
        self,
        texts: List[str],
        background_texts: Optional[List[str]] = None,
        max_samples: int = 100
    ) -> shap.Explanation:
        """
        Generate SHAP explanations
        
        Args:
            texts: Texts to explain
            background_texts: Background dataset for SHAP
            max_samples: Maximum number of background samples
            
        Returns:
            SHAP explanation object
        """
        logger.info(f"Generating SHAP explanations for {len(texts)} texts...")
        
        # Use subset of texts as background if not provided
        if background_texts is None:
            background_texts = texts[:min(50, len(texts))]
        
        # Create SHAP explainer
        explainer = shap.Explainer(
            self.predict_proba,
            background_texts[:max_samples]
        )
        
        # Get SHAP values
        shap_values = explainer(texts)
        
        return shap_values
    
    def visualize_shap(
        self,
        shap_values,
        save_path: Optional[Path] = None,
        plot_type: str = "waterfall"
    ):
        """
        Visualize SHAP values
        
        Args:
            shap_values: SHAP explanation object
            save_path: Path to save visualization
            plot_type: Type of plot (waterfall, bar, beeswarm)
        """
        plt.figure(figsize=(12, 6))
        
        if plot_type == "waterfall":
            shap.plots.waterfall(shap_values[0], show=False)
        elif plot_type == "bar":
            shap.plots.bar(shap_values, show=False)
        elif plot_type == "beeswarm":
            shap.plots.beeswarm(shap_values, show=False)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP visualization saved to {save_path}")
        
        plt.close()
    
    def visualize_attention_weights(
        self,
        text: str,
        tokens: List[str],
        attention_weights: torch.Tensor,
        save_path: Optional[Path] = None,
        layer: int = -1,
        head: int = 0
    ):
        """
        Visualize attention weights from transformer models
        
        Args:
            text: Original text
            tokens: Tokenized text
            attention_weights: Attention weights tensor
            save_path: Path to save visualization
            layer: Which layer to visualize (-1 for last)
            head: Which attention head to visualize
        """
        # Extract attention for specific layer and head
        if isinstance(attention_weights, tuple):
            attention = attention_weights[layer][0, head].cpu().detach().numpy()
        else:
            attention = attention_weights.cpu().detach().numpy()
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        
        sns.heatmap(
            attention,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='YlOrRd',
            cbar=True,
            square=True,
            ax=ax
        )
        
        ax.set_title(f'Attention Weights - Layer {layer}, Head {head}')
        ax.set_xlabel('Key Tokens')
        ax.set_ylabel('Query Tokens')
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Attention visualization saved to {save_path}")
        
        plt.close()
    
    def generate_comprehensive_report(
        self,
        texts: List[str],
        labels: List[int],
        output_dir: Path,
        num_samples: int = 20
    ):
        """
        Generate comprehensive explainability report
        
        Args:
            texts: List of texts to analyze
            labels: True labels
            output_dir: Directory to save reports
            num_samples: Number of samples to explain
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generating comprehensive explainability report for {num_samples} samples...")
        
        explanations = []
        
        for idx, (text, label) in enumerate(zip(texts[:num_samples], labels[:num_samples])):
            logger.info(f"Processing sample {idx + 1}/{num_samples}")
            
            try:
                # LIME explanation
                lime_exp, interpretation = self.explain_with_lime(text)
                
                # Save LIME visualization
                lime_path = output_dir / f"lime_sample_{idx}.png"
                self.visualize_lime(lime_exp, save_path=lime_path, show=False)
                
                # Add to report
                interpretation['true_label'] = self.class_names[label]
                interpretation['sample_id'] = idx
                explanations.append(interpretation)
                
            except Exception as e:
                logger.error(f"Error explaining sample {idx}: {e}")
                continue
        
        # Save explanations to JSON
        import json
        report_path = output_dir / "explainability_report.json"
        with open(report_path, 'w') as f:
            json.dump(explanations, f, indent=2)
        
        logger.info(f"Explainability report saved to {report_path}")
        
        # Create summary statistics
        self._create_summary_statistics(explanations, output_dir)
    
    def _create_summary_statistics(
        self,
        explanations: List[Dict],
        output_dir: Path
    ):
        """
        Create summary statistics from explanations
        """
        # Convert to DataFrame
        df = pd.DataFrame(explanations)
        
        # Calculate statistics
        stats = {
            'total_samples': len(df),
            'avg_confidence': df['confidence'].mean(),
            'correct_predictions': sum(
                df['predicted_class'] == df['true_label']
            ),
            'accuracy': sum(df['predicted_class'] == df['true_label']) / len(df)
        }
        
        # Save statistics
        stats_path = output_dir / "summary_statistics.json"
        import json
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Summary statistics saved to {stats_path}")
        
        # Create confidence distribution plot
        plt.figure(figsize=(10, 6))
        plt.hist(df['confidence'], bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence Distribution')
        plt.savefig(output_dir / "confidence_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()


class FeatureImportanceAnalyzer:
    """
    Analyze feature importance across the dataset
    """
    
    def __init__(self):
        self.feature_scores = {}
    
    def aggregate_lime_explanations(
        self,
        explanations: List[Dict]
    ) -> pd.DataFrame:
        """
        Aggregate LIME explanations to find most important features
        
        Args:
            explanations: List of LIME explanation dictionaries
            
        Returns:
            DataFrame with aggregated feature importance
        """
        all_features = {}
        
        for exp in explanations:
            for feature, score in exp['feature_importance'].items():
                if feature not in all_features:
                    all_features[feature] = []
                all_features[feature].append(abs(score))
        
        # Calculate statistics
        feature_stats = []
        for feature, scores in all_features.items():
            feature_stats.append({
                'feature': feature,
                'mean_importance': np.mean(scores),
                'std_importance': np.std(scores),
                'max_importance': np.max(scores),
                'frequency': len(scores)
            })
        
        df = pd.DataFrame(feature_stats)
        df = df.sort_values('mean_importance', ascending=False)
        
        return df
    
    def visualize_top_features(
        self,
        feature_df: pd.DataFrame,
        top_n: int = 20,
        save_path: Optional[Path] = None
    ):
        """
        Visualize top important features
        """
        top_features = feature_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.barh(
            range(len(top_features)),
            top_features['mean_importance'],
            xerr=top_features['std_importance'],
            alpha=0.7
        )
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'])
        ax.set_xlabel('Mean Absolute Importance')
        ax.set_title(f'Top {top_n} Most Important Features')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
