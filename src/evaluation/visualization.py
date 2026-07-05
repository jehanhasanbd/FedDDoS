"""Visualization tools for DoS classification evaluation."""

import logging
from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Comprehensive visualization tools for model evaluation.

    Provides plots for:
    - Confusion matrices
    - ROC curves
    - Feature importance
    - Learning curves
    - Performance comparison
    """

    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """Initialize visualizer with style."""
        plt.style.use(style)
        sns.set_palette('husl')

    def plot_confusion_matrix(
            self,
            y_true: np.ndarray,
            y_pred: np.ndarray,
            classes: List[str],
            title: str = 'Confusion Matrix',
            figsize: Tuple[int, int] = (10, 8),
            cmap: str = 'Blues',
            normalize: bool = False,
            save_path: Optional[str] = None
    ):
        """Plot confusion matrix with customization."""
        cm = confusion_matrix(y_true, y_pred)
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap=cmap,
            xticklabels=classes,
            yticklabels=classes,
            cbar_kws={'label': 'Normalized' if normalize else 'Count'},
            ax=ax
        )

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Labels', fontsize=12)
        ax.set_ylabel('True Labels', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_roc_curves(
            self,
            y_true: np.ndarray,
            y_proba: np.ndarray,
            classes: List[str],
            title: str = 'ROC Curves',
            figsize: Tuple[int, int] = (10, 8),
            save_path: Optional[str] = None
    ):
        """Plot ROC curves for multi-class classification."""
        n_classes = len(classes)
        y_true_bin = label_binarize(y_true, classes=range(n_classes))

        fpr = {}
        tpr = {}
        roc_auc = {}

        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        fig, ax = plt.subplots(figsize=figsize)

        # Plot each class
        for i in range(min(5, n_classes)):
            ax.plot(
                fpr[i], tpr[i],
                label=f'{classes[i]} (AUC = {roc_auc[i]:.3f})'
            )

        # Plot random line
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(
            self,
            importance_df: pd.DataFrame,
            title: str = 'Feature Importance',
            figsize: Tuple[int, int] = (10, 8),
            top_n: Optional[int] = None,
            save_path: Optional[str] = None
    ):
        """Plot feature importance."""
        if top_n:
            importance_df = importance_df.head(top_n)

        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.barh(importance_df['feature'], importance_df['importance'])
        ax.bar_label(bars, fmt='%.3f')

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_ylabel('Features', fontsize=12)
        ax.invert_yaxis()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_learning_curve(
            self,
            train_scores: List[float],
            val_scores: List[float],
            title: str = 'Learning Curve',
            figsize: Tuple[int, int] = (10, 6),
            save_path: Optional[str] = None
    ):
        """Plot learning curve showing training and validation performance."""
        fig, ax = plt.subplots(figsize=figsize)

        epochs = range(1, len(train_scores) + 1)
        ax.plot(epochs, train_scores, 'b-', label='Training Loss')
        ax.plot(epochs, val_scores, 'r-', label='Validation Loss')

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_class_distribution(
            self,
            y: Union[pd.Series, np.ndarray],
            title: str = 'Class Distribution',
            figsize: Tuple[int, int] = (12, 6),
            save_path: Optional[str] = None
    ):
        """Plot class distribution."""
        fig, ax = plt.subplots(figsize=figsize)

        if isinstance(y, pd.Series):
            value_counts = y.value_counts()
        else:
            unique, counts = np.unique(y, return_counts=True)
            value_counts = pd.Series(counts, index=unique)

        bars = ax.bar(value_counts.index, value_counts.values)
        ax.bar_label(bars)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()