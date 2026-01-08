"""
Comprehensive Metrics Calculator for Fake News Detection
MTech-Level Evaluation Suite
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
    matthews_corrcoef, cohen_kappa_score
)
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd


class MetricsCalculator:
    """
    Comprehensive metrics calculation for model evaluation
    """
    
    def __init__(self, class_names: List[str] = ["Fake", "Real"]):
        self.class_names = class_names
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_probs: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Calculate all evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Prediction probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of all metrics
        """
        # Convert to numpy arrays if needed
        if not isinstance(y_true, np.ndarray):
            y_true = np.array(y_true)
        if not isinstance(y_pred, np.ndarray):
            y_pred = np.array(y_pred)
        if y_probs is not None and not isinstance(y_probs, np.ndarray):
            y_probs = np.array(y_probs)
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary'
        )
        
        # Additional metrics
        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mcc': mcc,
            'kappa': kappa
        }
        
        # ROC-AUC (requires probabilities)
        if y_probs is not None:
            if len(y_probs.shape) > 1:
                # Multi-class probabilities
                roc_auc = roc_auc_score(y_true, y_probs[:, 1])
            else:
                roc_auc = roc_auc_score(y_true, y_probs)
            metrics['roc_auc'] = roc_auc
        
        return metrics
    
    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """Calculate confusion matrix"""
        return confusion_matrix(y_true, y_pred)
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Path = None,
        normalize: bool = False
    ):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save plot
            normalize: Whether to normalize the matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        
        plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray,
        save_path: Path = None
    ):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_probs: Prediction probabilities
            save_path: Path to save plot
        """
        # Convert to numpy arrays if needed
        if not isinstance(y_true, np.ndarray):
            y_true = np.array(y_true)
        if not isinstance(y_probs, np.ndarray):
            y_probs = np.array(y_probs)
        
        if len(y_probs.shape) > 1:
            y_probs = y_probs[:, 1]
        
        fpr, tpr, thresholds = roc_curve(y_true, y_probs)
        roc_auc = roc_auc_score(y_true, y_probs)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_probs: np.ndarray,
        save_path: Path = None
    ):
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: True labels
            y_probs: Prediction probabilities
            save_path: Path to save plot
        """
        # Convert to numpy arrays if needed
        if not isinstance(y_true, np.ndarray):
            y_true = np.array(y_true)
        if not isinstance(y_probs, np.ndarray):
            y_probs = np.array(y_probs)
        
        if len(y_probs.shape) > 1:
            y_probs = y_probs[:, 1]
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def generate_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Path = None
    ) -> str:
        """
        Generate detailed classification report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save report
            
        Returns:
            Classification report as string
        """
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            digits=4
        )
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
        
        return report
    
    def create_comprehensive_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_probs: np.ndarray,
        model_name: str,
        output_dir: Path
    ):
        """
        Create comprehensive evaluation report with all visualizations
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Prediction probabilities
            model_name: Name of the model
            output_dir: Directory to save outputs
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate all metrics
        metrics = self.calculate_all_metrics(y_true, y_pred, y_probs)
        
        # Save metrics
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(output_dir / f"{model_name}_metrics.csv", index=False)
        
        # Confusion matrix
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=output_dir / f"{model_name}_confusion_matrix.png"
        )
        
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=output_dir / f"{model_name}_confusion_matrix_normalized.png",
            normalize=True
        )
        
        # ROC curve
        self.plot_roc_curve(
            y_true, y_probs,
            save_path=output_dir / f"{model_name}_roc_curve.png"
        )
        
        # Precision-Recall curve
        self.plot_precision_recall_curve(
            y_true, y_probs,
            save_path=output_dir / f"{model_name}_pr_curve.png"
        )
        
        # Classification report
        report = self.generate_classification_report(
            y_true, y_pred,
            save_path=output_dir / f"{model_name}_classification_report.txt"
        )
        
        print(f"\n{'='*50}")
        print(f"Evaluation Report for {model_name}")
        print(f"{'='*50}")
        print(report)
        print(f"\nAll visualizations saved to {output_dir}")
