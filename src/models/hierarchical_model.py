"""Hierarchical classification model for DoS attacks."""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class HierarchicalDoSClassifier(BaseEstimator, ClassifierMixin):
    """
    Hierarchical classifier for DoS attack classification.

    Uses a two-level approach:
    1. Main classifier for all 12 classes
    2. Binary classifier for ambiguous classes (SYN flood, SynonymousIP flood)
    """

    def __init__(
            self,
            binary_classes: List[str] = None,
            main_model_type: str = 'xgboost',
            binary_model_type: str = 'randomforest',
            main_model_params: Optional[Dict] = None,
            binary_model_params: Optional[Dict] = None,
            random_state: int = 42
    ):
        """
        Initialize hierarchical classifier.

        Args:
            binary_classes: List of class names for binary refinement
            main_model_type: Type of main classifier ('xgboost', 'randomforest', 'decisiontree')
            binary_model_type: Type of binary classifier
            main_model_params: Parameters for main model
            binary_model_params: Parameters for binary model
            random_state: Random seed
        """
        self.binary_classes = binary_classes or ['SYN flood', 'SynonymousIP flood']
        self.main_model_type = main_model_type
        self.binary_model_type = binary_model_type
        self.main_model_params = main_model_params or {}
        self.binary_model_params = binary_model_params or {}
        self.random_state = random_state

        # Initialize models
        self.main_model = self._create_model(main_model_type, main_model_params)
        self.binary_model = self._create_model(binary_model_type, binary_model_params)

        # Initialize preprocessing
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        # Track fitted state
        self.fitted = False

    def _create_model(self, model_type: str, params: Dict) -> BaseEstimator:
        """Create a model instance based on type."""
        model_map = {
            'xgboost': XGBClassifier,
            'randomforest': RandomForestClassifier,
            'decisiontree': DecisionTreeClassifier
        }

        model_class = model_map.get(model_type.lower())
        if model_class is None:
            raise ValueError(f"Unsupported model type: {model_type}")

        # Set random state if available
        if 'random_state' not in params:
            params['random_state'] = self.random_state

        return model_class(**params)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Fit the hierarchical classifier.

        Args:
            X: Feature dataframe
            y: Target series
        """
        logger.info("Fitting hierarchical classifier")

        # Encode labels
        self.label_encoder.fit(y)
        y_encoded = self.label_encoder.transform(y)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data for main and binary models
        binary_mask = y.isin(self.binary_classes)
        y_main = y_encoded.copy()
        y_binary = y_encoded[binary_mask]
        X_binary = X_scaled[binary_mask]
        y_binary_labels = y[binary_mask]

        logger.info(f"Training main model on {len(X)} samples")
        # Train main model on all data
        self.main_model.fit(X_scaled, y_encoded)

        if len(X_binary) > 0:
            logger.info(f"Training binary model on {len(X_binary)} samples")
            # Encode binary labels
            binary_encoder = LabelEncoder()
            y_binary_encoded = binary_encoder.fit_transform(y_binary_labels)
            self.binary_encoder = binary_encoder
            self.binary_model.fit(X_binary, y_binary_encoded)
        else:
            logger.warning("No binary class samples found. Binary model not trained.")

        self.fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict classes for input data."""
        if not self.fitted:
            raise ValueError("Model not fitted yet")

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Get main predictions
        main_pred = self.main_model.predict(X_scaled)
        main_labels = self.label_encoder.inverse_transform(main_pred)

        # Refine binary class predictions
        final_predictions = []
        for i, label in enumerate(main_labels):
            if label in self.binary_classes:
                # Get binary prediction
                sample = X_scaled[i].reshape(1, -1)
                binary_pred = self.binary_model.predict(sample)
                binary_label = self.binary_encoder.inverse_transform(binary_pred)[0]
                final_predictions.append(binary_label)
            else:
                final_predictions.append(label)

        return np.array(final_predictions)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.fitted:
            raise ValueError("Model not fitted yet")

        X_scaled = self.scaler.transform(X)
        return self.main_model.predict_proba(X_scaled)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the main model."""
        if not self.fitted:
            raise ValueError("Model not fitted yet")

        if hasattr(self.main_model, 'feature_importances_'):
            importance = self.main_model.feature_importances_
            features = self.scaler.feature_names_in_
            return pd.DataFrame({
                'feature': features,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return None