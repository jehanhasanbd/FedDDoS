"""Unit tests for data preprocessing module."""

import pytest
import pandas as pd
import numpy as np
from src.data.preprocessing import DataPreprocessor, PreprocessingConfig


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'feature1': [1, 2, 3, 100, 5, np.inf, 7],
            'feature2': [10, 20, 30, 40, 50, 60, np.nan],
            'Attack Type': ['A', 'B', 'A', 'B', 'A', 'B', 'A']
        })

    def test_clean_data(self, sample_data):
        """Test data cleaning functionality."""
        preprocessor = DataPreprocessor(PreprocessingConfig())
        cleaned = preprocessor.clean_data(sample_data)

        # Should remove NaN and inf
        assert len(cleaned) == 5  # Original had 7, remove inf and nan rows
        assert not cleaned.isnull().any().any()
        assert not np.isinf(cleaned.select_dtypes(include=['number'])).any().any()

    def test_remove_outliers_iqr(self):
        """Test IQR outlier removal."""
        df = pd.DataFrame({
            'feature': [1, 2, 3, 4, 5, 100, 200, 300]
        })
        preprocessor = DataPreprocessor(PreprocessingConfig(iqr_factor=1.5))
        cleaned = preprocessor.remove_outliers_iqr(df)

        # Should remove extreme outliers
        assert len(cleaned) < len(df)
        assert 300 not in cleaned.values