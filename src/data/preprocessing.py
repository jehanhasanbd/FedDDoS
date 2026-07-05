"""Data preprocessing module for DoS attack classification."""

import logging
from typing import Optional, List, Tuple
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""
    iqr_factor: float = 3.0
    handle_infinite: bool = True
    handle_nan: bool = True
    handle_duplicates: bool = True
    drop_columns: Optional[List[str]] = None
    target_column: str = 'Attack Type'


class DataPreprocessor:
    """
    Data preprocessing pipeline for DoS attack classification.

    Handles:
    - Data loading and merging
    - Cleaning (infinite values, NaN, duplicates)
    - Outlier removal using IQR
    - Feature scaling and encoding
    - Train-test splitting
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.fitted = False

    def load_datasets(self, file_paths: List[str]) -> pd.DataFrame:
        """
        Load multiple CSV datasets and concatenate them.

        Args:
            file_paths: List of paths to CSV files

        Returns:
            Concatenated DataFrame
        """
        logger.info(f"Loading {len(file_paths)} datasets")
        dataframes = []

        for path in file_paths:
            try:
                df = pd.read_csv(path)
                dataframes.append(df)
                logger.debug(f"Loaded {path}: {df.shape}")
            except Exception as e:
                logger.error(f"Error loading {path}: {e}")
                raise

        return pd.concat(dataframes, ignore_index=True)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cleaning operations to the dataframe.

        Args:
            df: Input dataframe

        Returns:
            Cleaned dataframe
        """
        logger.info("Starting data cleaning")
        clean_df = df.copy()

        # Handle infinite values
        if self.config.handle_infinite:
            clean_df = clean_df.replace([np.inf, -np.inf], np.nan)
            logger.debug("Replaced infinite values with NaN")

        # Drop specified columns
        if self.config.drop_columns:
            existing_cols = [col for col in self.config.drop_columns
                             if col in clean_df.columns]
            if existing_cols:
                clean_df.drop(columns=existing_cols, inplace=True)
                logger.debug(f"Dropped columns: {existing_cols}")

        # Remove duplicates
        if self.config.handle_duplicates:
            initial_shape = clean_df.shape
            clean_df.drop_duplicates(inplace=True)
            logger.debug(f"Removed {initial_shape[0] - clean_df.shape[0]} duplicates")

        # Remove rows with NaN values
        if self.config.handle_nan:
            initial_shape = clean_df.shape
            clean_df.dropna(inplace=True)
            logger.debug(f"Removed {initial_shape[0] - clean_df.shape[0]} rows with NaN")

        return clean_df

    def remove_outliers_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove outliers using IQR method.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with outliers removed
        """
        logger.info(f"Removing outliers with IQR factor {self.config.iqr_factor}")
        numeric_cols = df.select_dtypes(include=['number']).columns
        trimmed_df = df.copy()

        for col in numeric_cols:
            Q1 = trimmed_df[col].quantile(0.25)
            Q3 = trimmed_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - self.config.iqr_factor * IQR
            upper_bound = Q3 + self.config.iqr_factor * IQR

            trimmed_df = trimmed_df[
                (trimmed_df[col] >= lower_bound) &
                (trimmed_df[col] <= upper_bound)
                ]

        logger.debug(f"Removed {df.shape[0] - trimmed_df.shape[0]} outlier rows")
        return trimmed_df

    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        Scale features using StandardScaler.

        Args:
            X: Feature dataframe
            fit: Whether to fit the scaler or use existing

        Returns:
            Scaled features as numpy array
        """
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def encode_labels(self, y: pd.Series, fit: bool = True) -> np.ndarray:
        """
        Encode labels using LabelEncoder.

        Args:
            y: Target series
            fit: Whether to fit the encoder or use existing

        Returns:
            Encoded labels
        """
        if fit:
            return self.label_encoder.fit_transform(y)
        return self.label_encoder.transform(y)

    def process_data(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Complete preprocessing pipeline.

        Args:
            df: Input dataframe
            target_col: Target column name

        Returns:
            Tuple of (features, labels)
        """
        target_col = target_col or self.config.target_column

        # Separate features and target
        if target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")

        # Clean and preprocess
        df_clean = self.clean_data(df)
        df_clean = self.remove_outliers_iqr(df_clean)

        # Separate again after cleaning
        X_clean = df_clean.drop(columns=[target_col])
        y_clean = df_clean[target_col]

        # Scale and encode
        X_scaled = self.scale_features(X_clean, fit=not self.fitted)
        y_encoded = self.encode_labels(y_clean, fit=not self.fitted)

        self.fitted = True
        return X_scaled, y_encoded

    def get_feature_names(self) -> List[str]:
        """Get feature names from the fitted scaler."""
        return self.scaler.feature_names_in_.tolist() if hasattr(self.scaler, 'feature_names_in_') else []