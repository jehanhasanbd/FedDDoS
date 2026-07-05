#!/usr/bin/env python
"""Complete pipeline for DoS attack classification research."""

import logging
import sys
from pathlib import Path
import yaml
import pandas as pd
import numpy as np
from typing import Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocessing import DataPreprocessor, PreprocessingConfig
from src.models.hierarchical_model import HierarchicalDoSClassifier
from src.evaluation.metrics import ModelEvaluator
from src.evaluation.visualization import Visualizer
from src.training.hyperparameter_tuning import HyperparameterOptimizer
from src.training.cross_validation import CrossValidator
from src.training.train import ModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DoSClassificationPipeline:
    """Complete pipeline for DoS attack classification."""

    def __init__(self, config_path: str):
        """Initialize pipeline with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Initialize components
        self.preprocessor = None
        self.model = None
        self.evaluator = None
        self.visualizer = Visualizer()
        self.optimizer = None

    def load_and_preprocess_data(self) -> pd.DataFrame:
        """Load and preprocess all datasets."""
        logger.info("Loading and preprocessing data...")

        # Setup preprocessor
        preprocess_config = PreprocessingConfig(
            iqr_factor=self.config['preprocessing']['iqr_factor'],
            drop_columns=self.config['data']['drop_columns']
        )
        self.preprocessor = DataPreprocessor(preprocess_config)

        # Load datasets
        data_dir = Path(self.config['data']['raw_path'])
        dataset_files = self.config['data']['datasets']
        file_paths = [str(data_dir / f) for f in dataset_files]

        df = self.preprocessor.load_datasets(file_paths)
        logger.info(f"Loaded {len(df)} samples from {len(dataset_files)} files")

        # Clean and preprocess
        df = self.preprocessor.clean_data(df)
        df = self.preprocessor.remove_outliers_iqr(df)

        logger.info(f"After preprocessing: {len(df)} samples")
        return df

    def optimize_hyperparameters(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Optimize hyperparameters for models."""
        logger.info("Starting hyperparameter optimization...")

        # Prepare data
        target_col = self.config['data'].get('target_column', 'Attack Type')
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        # Scale features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Initialize optimizer
        self.optimizer = HyperparameterOptimizer(
            model_type='xgboost',
            n_trials=self.config['training']['n_trials'],
            cv_folds=self.config['training']['cv_folds'],
            random_state=self.config['data']['random_state']
        )

        # Run optimization
        results = self.optimizer.optimize(X_scaled, y_encoded)

        # Save results
        results_dir = Path(self.config['data']['results_path'])
        results_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer.save_results(str(results_dir / 'hyperparameter_results.joblib'))

        return results

    def train_model(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train hierarchical model."""
        logger.info("Training hierarchical model...")

        # Get config
        model_config = self.config['models']

        # Prepare data
        target_col = self.config['data'].get('target_column', 'Attack Type')
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config['data']['test_size'],
            random_state=self.config['data']['random_state']
        )

        # Initialize and train model
        self.model = HierarchicalDoSClassifier(
            binary_classes=model_config['binary_classes'],
            main_model_type=model_config['hierarchical']['main_model']['type'],
            binary_model_type=model_config['hierarchical']['binary_model']['type'],
            main_model_params=model_config['hierarchical']['main_model']['params'],
            binary_model_params=model_config['hierarchical']['binary_model']['params']
        )

        self.model.fit(X_train, y_train)

        # Predict
        y_pred = self.model.predict(X_test)

        return {
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred,
            'X_train': X_train,
            'y_train': y_train
        }

    def evaluate_model(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate model performance."""
        logger.info("Evaluating model...")

        # Get class names
        classes = self.model.label_encoder.classes_

        # Initialize evaluator
        self.evaluator = ModelEvaluator(classes.tolist())

        # Get predictions and probabilities
        y_test = results['y_test']
        y_pred = results['y_pred']
        X_test = results['X_test']

        # Get probabilities
        try:
            y_proba = self.model.predict_proba(X_test)
        except:
            y_proba = None

        # Evaluate
        metrics = self.evaluator.evaluate_classification(
            self.model.label_encoder.transform(y_test),
            self.model.label_encoder.transform(y_pred),
            y_proba
        )

        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"F1 (macro): {metrics['f1_macro']:.4f}")

        return metrics

    def generate_plots(self, results: Dict[str, Any], metrics: Dict[str, Any]):
        """Generate all visualization plots."""
        logger.info("Generating visualizations...")

        classes = self.model.label_encoder.classes_.tolist()
        y_true_enc = self.model.label_encoder.transform(results['y_test'])
        y_pred_enc = self.model.label_encoder.transform(results['y_pred'])

        # Confusion matrix
        self.visualizer.plot_confusion_matrix(
            y_true_enc,
            y_pred_enc,
            classes,
            title='Confusion Matrix - Hierarchical Model'
        )

        # Class distribution
        self.visualizer.plot_class_distribution(
            results['y_test'],
            title='Test Set Class Distribution'
        )

        # Feature importance
        importance = self.model.get_feature_importance()
        if importance is not None:
            self.visualizer.plot_feature_importance(
                importance,
                title='Feature Importance - Main Model'
            )

    def run(self):
        """Run the complete pipeline."""
        try:
            # Load and preprocess data
            df = self.load_and_preprocess_data()

            # Optional: Hyperparameter optimization
            if self.config.get('training', {}).get('optimize_hyperparameters', False):
                self.optimize_hyperparameters(df)

            # Train model
            results = self.train_model(df)

            # Evaluate model
            metrics = self.evaluate_model(results)

            # Generate plots
            self.generate_plots(results, metrics)

            # Save results
            self.save_results(metrics)

            logger.info("Pipeline completed successfully!")

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

    def save_results(self, metrics: Dict[str, Any]):
        """Save evaluation results."""
        results_dir = Path(self.config['data']['results_path'])
        results_dir.mkdir(parents=True, exist_ok=True)

        # Save metrics summary
        summary_df = self.evaluator.get_summary()
        summary_df.to_csv(results_dir / 'metrics_summary.csv', index=False)

        # Save per-class performance
        per_class_df = self.evaluator.get_per_class_performance()
        if not per_class_df.empty:
            per_class_df.to_csv(results_dir / 'per_class_performance.csv', index=False)

        logger.info(f"Results saved to {results_dir}")


def main():
    """Main entry point."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    pipeline = DoSClassificationPipeline(str(config_path))
    pipeline.run()


if __name__ == "__main__":
    main()