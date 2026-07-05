"""Hyperparameter optimization for DoS classification models."""

import logging
import warnings
from typing import Dict, Any, Optional, List, Tuple, Callable
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, make_scorer
import optuna
from optuna.samplers import TPESampler, CmaEsSampler, RandomSampler
from optuna.pruners import MedianPruner, HyperbandPruner
import joblib

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """
    Hyperparameter optimization using Optuna.

    Supports multiple models and optimization strategies.
    """

    def __init__(
            self,
            model_type: str = 'xgboost',
            n_trials: int = 20,
            cv_folds: int = 5,
            scoring: str = 'accuracy',
            sampler: str = 'tpe',
            random_state: int = 42,
            n_jobs: int = -1,
            timeout: Optional[int] = None,
            study_name: Optional[str] = None,
            storage: Optional[str] = None
    ):
        """
        Initialize hyperparameter optimizer.

        Args:
            model_type: Type of model ('xgboost', 'randomforest', 'gradientboosting', 'decisiontree')
            n_trials: Number of optimization trials
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric ('accuracy', 'f1_macro', 'f1_weighted')
            sampler: Sampler type ('tpe', 'cmaes', 'random')
            random_state: Random seed
            n_jobs: Number of parallel jobs (-1 for all cores)
            timeout: Timeout in seconds for optimization
            study_name: Name for the Optuna study
            storage: Storage URL for Optuna (e.g., 'sqlite:///study.db')
        """
        self.model_type = model_type.lower()
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.timeout = timeout
        self.study_name = study_name or f"{model_type}_optimization"
        self.storage = storage

        # Set scoring
        self.scoring = self._get_scoring_function(scoring)

        # Set sampler
        self.sampler = self._get_sampler(sampler, random_state)

        # Results storage
        self.best_params = None
        self.best_score = None
        self.study = None
        self.optimization_results = None

    def _get_scoring_function(self, scoring: str) -> Callable:
        """Get scoring function for cross-validation."""
        scoring_map = {
            'accuracy': make_scorer(accuracy_score),
            'f1_macro': make_scorer(f1_score, average='macro'),
            'f1_weighted': make_scorer(f1_score, average='weighted'),
        }

        if scoring not in scoring_map:
            logger.warning(f"Scoring {scoring} not recognized, using accuracy")
            return scoring_map['accuracy']
        return scoring_map[scoring]

    def _get_sampler(self, sampler: str, random_state: int) -> optuna.samplers.BaseSampler:
        """Get Optuna sampler."""
        if sampler.lower() == 'tpe':
            return TPESampler(seed=random_state)
        elif sampler.lower() == 'cmaes':
            return CmaEsSampler(seed=random_state)
        elif sampler.lower() == 'random':
            return RandomSampler(seed=random_state)
        else:
            logger.warning(f"Sampler {sampler} not recognized, using TPE")
            return TPESampler(seed=random_state)

    def _get_model_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Define hyperparameter search space for each model type.

        Args:
            trial: Optuna trial object

        Returns:
            Dictionary of model parameters
        """
        if self.model_type == 'xgboost':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 25),
                'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'gamma': trial.suggest_float('gamma', 0.0, 10.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'verbosity': 0,
                'tree_method': 'hist'
            }

        elif self.model_type == 'randomforest':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 5, 50),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                'random_state': self.random_state,
                'n_jobs': self.n_jobs
            }

        elif self.model_type == 'gradientboosting':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 25),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'random_state': self.random_state
            }

        elif self.model_type == 'decisiontree':
            return {
                'max_depth': trial.suggest_int('max_depth', 3, 50),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'criterion': trial.suggest_categorical('criterion', ['gini', 'entropy']),
                'random_state': self.random_state
            }

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _create_model(self, params: Dict[str, Any]) -> BaseEstimator:
        """Create model instance with given parameters."""
        if self.model_type == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier(**params)
        elif self.model_type == 'randomforest':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(**params)
        elif self.model_type == 'gradientboosting':
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(**params)
        elif self.model_type == 'decisiontree':
            from sklearn.tree import DecisionTreeClassifier
            return DecisionTreeClassifier(**params)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _objective(self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
        """
        Objective function for Optuna optimization.

        Args:
            trial: Optuna trial
            X: Training features
            y: Training labels

        Returns:
            Cross-validation score
        """
        try:
            # Get parameters for this trial
            params = self._get_model_params(trial)

            # Create model
            model = self._create_model(params)

            # Perform cross-validation
            cv = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=self.random_state
            )

            scores = cross_val_score(
                model,
                X,
                y,
                cv=cv,
                scoring=self.scoring,
                n_jobs=self.n_jobs
            )

            return scores.mean()

        except Exception as e:
            logger.warning(f"Trial failed: {e}")
            return 0.0

    def optimize(
            self,
            X: np.ndarray,
            y: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.

        Args:
            X: Training features
            y: Training labels
            X_val: Optional validation features (if provided, no CV is used)
            y_val: Optional validation labels

        Returns:
            Dictionary with optimization results
        """
        logger.info(f"Starting hyperparameter optimization for {self.model_type}")
        logger.info(f"Trials: {self.n_trials}, CV folds: {self.cv_folds}")

        # Create study
        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            sampler=self.sampler,
            pruner=MedianPruner(),
            direction='maximize',
            load_if_exists=True
        )

        # Run optimization with or without validation set
        if X_val is not None and y_val is not None:
            # Use validation set directly (no CV)
            def objective_with_val(trial):
                params = self._get_model_params(trial)
                model = self._create_model(params)
                model.fit(X, y)
                y_pred = model.predict(X_val)
                score = self.scoring(y_val, y_pred)
                return score

            self.study.optimize(
                objective_with_val,
                n_trials=self.n_trials,
                timeout=self.timeout,
                n_jobs=1
            )
        else:
            # Use cross-validation
            self.study.optimize(
                lambda trial: self._objective(trial, X, y),
                n_trials=self.n_trials,
                timeout=self.timeout,
                n_jobs=1
            )

        # Store results
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        # Get optimization results
        self.optimization_results = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'best_trial': self.study.best_trial.number,
            'n_trials': len(self.study.trials),
            'study': self.study
        }

        logger.info(f"Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")

        return self.optimization_results

    def get_best_model(self) -> BaseEstimator:
        """
        Get the best model with optimal parameters.

        Returns:
            Trained model with best parameters
        """
        if self.best_params is None:
            raise ValueError("No optimization results found. Run optimize() first.")

        model = self._create_model(self.best_params)
        return model

    def get_optimization_history(self) -> pd.DataFrame:
        """
        Get optimization history as DataFrame.

        Returns:
            DataFrame with trial history
        """
        if self.study is None:
            return pd.DataFrame()

        trials_df = self.study.trials_dataframe()
        return trials_df

    def plot_optimization_history(self):
        """Plot optimization history."""
        try:
            import matplotlib.pyplot as plt

            if self.study is None:
                print("No optimization results found.")
                return

            trials_df = self.study.trials_dataframe()

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Plot convergence
            axes[0].plot(trials_df['number'], trials_df['value'])
            axes[0].set_xlabel('Trial')
            axes[0].set_ylabel('Score')
            axes[0].set_title('Optimization Convergence')
            axes[0].grid(True)

            # Plot distribution
            axes[1].hist(trials_df['value'], bins=20, edgecolor='black')
            axes[1].set_xlabel('Score')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Score Distribution')
            axes[1].grid(True)

            plt.tight_layout()
            plt.show()

        except ImportError:
            logger.warning("Matplotlib not available for plotting")

    def save_results(self, filepath: str):
        """
        Save optimization results.

        Args:
            filepath: Path to save results
        """
        results = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'model_type': self.model_type,
            'n_trials': self.n_trials,
            'cv_folds': self.cv_folds
        }

        joblib.dump(results, filepath)
        logger.info(f"Results saved to {filepath}")

    def load_results(self, filepath: str):
        """
        Load optimization results.

        Args:
            filepath: Path to load results from
        """
        results = joblib.load(filepath)
        self.best_params = results['best_params']
        self.best_score = results['best_score']
        logger.info(f"Results loaded from {filepath}")