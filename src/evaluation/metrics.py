"""Evaluation metrics for DoS classification."""

import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for DoS classification.

    Provides:
    - Standard classification metrics
    - Multi-class ROC-AUC
    - Confusion matrix analysis
    - Per-class performance metrics
    """

    def __init__(self, classes: List[str]):
        """
        Initialize evaluator with class names.

        Args:
            classes: List of class names in order
        """
        self.classes = classes
        self.results = {}

    def evaluate_classification(
            self,
            y_true: np.ndarray,
            y_pred: np.ndarray,
            y_proba: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Evaluate classification performance.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }

        # Per-class metrics
        per_class = {}
        for i, class_name in enumerate(self.classes):
            mask = (y_true == i)
            if mask.sum() > 0:
                class_pred = y_pred[mask]
                class_true = y_true[mask]
                per_class[class_name] = {
                    'precision': precision_score(class_true, class_pred, average='binary', zero_division=0),
                    'recall': recall_score(class_true, class_pred, average='binary', zero_division=0),
                    'f1': f1_score(class_true, class_pred, average='binary', zero_division=0),
                    'support': mask.sum()
                }

        metrics['per_class'] = per_class

        # ROC-AUC if probabilities provided
        if y_proba is not None:
            try:
                y_true_bin = label_binarize(y_true, classes=range(len(self.classes)))
                metrics['roc_auc_macro'] = roc_auc_score(y_true_bin, y_proba, average='macro')
                metrics['roc_auc_weighted'] = roc_auc_score(y_true_bin, y_proba, average='weighted')
            except Exception as e:
                logger.warning(f"Could not compute ROC-AUC: {e}")

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)

        # Classification report
        metrics['classification_report'] = classification_report(
            y_true, y_pred,
            target_names=self.classes,
            zero_division=0
        )

        self.results = metrics
        return metrics

    def get_summary(self) -> pd.DataFrame:
        """Get summary of evaluation results as DataFrame."""
        if not self.results:
            return pd.DataFrame()

        summary = {
            'Metric': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)',
                       'F1 (Macro)', 'Precision (Weighted)', 'Recall (Weighted)', 'F1 (Weighted)']
        }
        values = [
            self.results.get('accuracy', 0),
            self.results.get('precision_macro', 0),
            self.results.get('recall_macro', 0),
            self.results.get('f1_macro', 0),
            self.results.get('precision_weighted', 0),
            self.results.get('recall_weighted', 0),
            self.results.get('f1_weighted', 0)
        ]

        if 'roc_auc_macro' in self.results:
            summary['Metric'].append('ROC-AUC (Macro)')
            values.append(self.results['roc_auc_macro'])
            summary['Metric'].append('ROC-AUC (Weighted)')
            values.append(self.results['roc_auc_weighted'])

        summary['Value'] = values
        return pd.DataFrame(summary)

    def get_per_class_performance(self) -> pd.DataFrame:
        """Get per-class performance metrics as DataFrame."""
        if not self.results or 'per_class' not in self.results:
            return pd.DataFrame()

        data = []
        for class_name, metrics in self.results['per_class'].items():
            data.append({
                'Class': class_name,
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1': metrics['f1'],
                'Support': metrics['support']
            })

        return pd.DataFrame(data).sort_values('F1', ascending=False)