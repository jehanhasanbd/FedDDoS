"""Model training utilities."""

import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Model training with progress tracking and checkpointing.
    """

    def __init__(
            self,
            random_state: int = 42,
            test_size: float = 0.2,
            validation_size: float = 0.1
    ):
        """
        Initialize model trainer.

        Args:
            random_state: Random seed
            test_size: Test set proportion
            validation_size: Validation set proportion (from training data)
        """
        self.random_state = random_state
        self.test_size = test_size
        self.validation_size = validation_size
        self.history = []

    def split_data(
            self,
            X: pd.DataFrame,
            y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.

        Args:
            X: Features
            y: Labels

        Returns:
            Train/test split
        """
        return train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

    def train_model(
            self,
            model: BaseEstimator,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            **fit_params
    ) -> Dict[str, Any]:
        """
        Train model with optional validation tracking.

        Args:
            model: Model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            **fit_params: Additional fit parameters

        Returns:
            Dictionary with training results
        """
        logger.info(f"Training {model.__class__.__name__}")

        # Train model
        model.fit(X_train, y_train, **fit_params)

        results = {
            'model': model,
            'train_score': model.score(X_train, y_train)
        }

        if X_val is not None and y_val is not None:
            results['validation_score'] = model.score(X_val, y_val)

        self.history.append(results)

        return results