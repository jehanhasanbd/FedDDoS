"""Cross-validation utilities for model evaluation."""

import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    learning_curve
)
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    make_scorer
)

logger = logging.getLogger(__name__)


class CrossValidator:
    """
    Advanced cross-validation for model evaluation.

    Provides:
    - Stratified K-fold CV
    - Multiple metric evaluation
    - Learning curves
    - Feature importance stability
    """

    def __init__(
            self,
            n_folds: int = 5,
            random_state: int = 42,
            scoring_metrics: Optional[List[str]] = None
    ):
        """
        Initialize cross-validator.

        Args:
            n_folds: Number of folds
            random_state: Random seed
            scoring_metrics: List of metrics to compute
        """
        self.n_folds = n_folds
        self.random_state = random_state
        self.scoring_metrics = scoring_metrics or [
            'accuracy', 'precision_macro', 'recall_macro', 'f1_macro'
        ]
        self.cv = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=random_state
        )

    def evaluate_model(
            self,
            model: BaseEstimator,
            X: np.ndarray,
            y: np.ndarray,
            return_estimator: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate model using cross-validation.

        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            return_estimator: Whether to return fitted estimators

        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating model with {self.n_folds}-fold CV")

        # Define scoring functions
        scoring = {
            'accuracy': make_scorer(accuracy_score),
            'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
            'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
            'f1_macro': make_scorer(f1_score, average='macro', zero_division=0),
            'precision_weighted': make_scorer(precision_score, average='weighted', zero_division=0),
            'recall_weighted': make_scorer(recall_score, average='weighted', zero_division=0),
            'f1_weighted': make_scorer(f1_score, average='weighted', zero_division=0),
        }

        # Select scoring for this evaluation
        selected_scoring = {
            k: v for k, v in scoring.items()
            if k in self.scoring_metrics
        }

        # Perform cross-validation
        results = cross_validate(
            model,
            X,
            y,
            cv=self.cv,
            scoring=selected_scoring,
            return_estimator=return_estimator,
            n_jobs=-1,
            verbose=0
        )

        # Compile results
        evaluation = {
            'cv_results': results
        }

        # Add mean scores
        for metric in self.scoring_metrics:
            test_key = f'test_{metric}'
            if test_key in results:
                scores = results[test_key]
                evaluation[f'{metric}_mean'] = scores.mean()
                evaluation[f'{metric}_std'] = scores.std()
                evaluation[f'{metric}_min'] = scores.min()
                evaluation[f'{metric}_max'] = scores.max()

        logger.info(f"CV Accuracy: {evaluation.get('accuracy_mean', 0):.4f} ± {evaluation.get('accuracy_std', 0):.4f}")

        return evaluation

    def get_learning_curve(
            self,
            model: BaseEstimator,
            X: np.ndarray,
            y: np.ndarray,
            train_sizes: Optional[List[float]] = None,
            scoring: str = 'accuracy'
    ) -> Dict[str, Any]:
        """
        Compute learning curve.

        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            train_sizes: Training set sizes to evaluate
            scoring: Scoring metric

        Returns:
            Dictionary with learning curve data
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)

        logger.info("Computing learning curve")

        train_sizes_abs, train_scores, test_scores = learning_curve(
            model,
            X,
            y,
            train_sizes=train_sizes,
            cv=self.cv,
            scoring=make_scorer(accuracy_score),
            n_jobs=-1,
            random_state=self.random_state
        )

        return {
            'train_sizes': train_sizes_abs,
            'train_scores': train_scores,
            'test_scores': test_scores,
            'train_mean': train_scores.mean(axis=1),
            'train_std': train_scores.std(axis=1),
            'test_mean': test_scores.mean(axis=1),
            'test_std': test_scores.std(axis=1)
        }

    def get_stability_scores(self, estimators: List[BaseEstimator]) -> Dict[str, float]:
        """
        Calculate stability of feature importance across CV folds.

        Args:
            estimators: List of fitted estimators

        Returns:
            Dictionary with stability metrics
        """
        importances = []

        for estimator in estimators:
            if hasattr(estimator, 'feature_importances_'):
                importances.append(estimator.feature_importances_)

        if not importances:
            return {}

        importances = np.array(importances)

        stability = {
            'mean_importance': importances.mean(axis=0),
            'std_importance': importances.std(axis=0),
            'coeff_variation': importances.std(axis=0) / (importances.mean(axis=0) + 1e-10)
        }

        return stability