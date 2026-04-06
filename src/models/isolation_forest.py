"""
Isolation Forest Anomaly Detector — independent module for loading and inference.

Provides a self-contained anomaly detector that:
1. Loads the trained Isolation Forest model + scaler + artifacts
2. Extracts window-level statistical features from raw sequences
3. Predicts anomaly score and binary label

Usage:
    from src.models.isolation_forest import IsolationForestDetector

    detector = IsolationForestDetector.load(model_dir="Users/tonydinh/models/isolation_forest")
    results = detector.predict(X_windows)
    # results = [{'is_anomaly': True, 'anomaly_score': -0.12, 'label': 'anomaly'}, ...]
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector for Zabbix system metrics.

    Independently scoped — no LSTM dependency. Works directly on windowed
    time-series data by extracting statistical features per window.
    """

    def __init__(
        self,
        model,
        scaler,
        feature_names: List[str],
        feature_config: Dict,
        threshold: float,
        metrics: Optional[Dict] = None,
    ):
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.feature_config = feature_config
        self.threshold = threshold
        self.metrics = metrics or {}

    @classmethod
    def load(cls, model_dir: str) -> 'IsolationForestDetector':
        """Load a trained detector from a directory."""
        d = Path(model_dir)

        with open(d / "isolation_forest_model.pkl", 'rb') as f:
            model = pickle.load(f)

        with open(d / "isolation_forest_scaler.pkl", 'rb') as f:
            scaler = pickle.load(f)

        with open(d / "isolation_forest_artifacts.json", 'r') as f:
            artifacts = json.load(f)

        return cls(
            model=model,
            scaler=scaler,
            feature_names=artifacts['feature_names'],
            feature_config=artifacts.get('feature_extraction', {}),
            threshold=artifacts.get('threshold', 0.0),
            metrics=artifacts.get('metrics', {}),
        )

    @staticmethod
    def extract_window_stats(
        X_windows: np.ndarray,
        feature_cols: Optional[List[str]] = None,
    ) -> tuple:
        """
        Extract statistical features from windowed time-series data.

        Parameters
        ----------
        X_windows : np.ndarray, shape (n_samples, window_size, n_features)
        feature_cols : optional list of feature column names (for naming)

        Returns
        -------
        features : np.ndarray, shape (n_samples, n_features * 4)
            Concatenation of [mean, std, max, min] per feature.
        feature_names : list of str
        """
        win_mean = X_windows.mean(axis=1)
        win_std = X_windows.std(axis=1)
        win_max = X_windows.max(axis=1)
        win_min = X_windows.min(axis=1)

        features = np.concatenate([win_mean, win_std, win_max, win_min], axis=1)

        n_feats = X_windows.shape[2]
        if feature_cols is None:
            feature_cols = [f"feat_{i}" for i in range(n_feats)]

        feature_names = (
            [f"mean_{c}" for c in feature_cols]
            + [f"std_{c}" for c in feature_cols]
            + [f"max_{c}" for c in feature_cols]
            + [f"min_{c}" for c in feature_cols]
        )
        return features, feature_names

    def predict(
        self,
        X_windows: np.ndarray,
        feature_cols: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Predict anomaly for each window.

        Parameters
        ----------
        X_windows : np.ndarray, shape (n_samples, window_size, n_features)
        feature_cols : optional list of metric feature column names

        Returns
        -------
        list of dicts with:
            is_anomaly : bool
            anomaly_score : float  (lower = more anomalous in sklearn convention)
            label : str  ('normal' or 'anomaly')
        """
        features, _ = self.extract_window_stats(X_windows, feature_cols)
        features_sc = self.scaler.transform(features)

        # sklearn: decision_function returns signed anomaly score
        # negative = anomaly, positive = normal
        scores = self.model.decision_function(features_sc)
        # sklearn: predict returns 1 (normal) or -1 (anomaly)
        preds = self.model.predict(features_sc)

        results = []
        for score, pred in zip(scores, preds):
            is_anomaly = pred == -1
            results.append({
                'is_anomaly': bool(is_anomaly),
                'anomaly_score': float(score),
                'label': 'anomaly' if is_anomaly else 'normal',
            })
        return results

    def score_windows(
        self,
        X_windows: np.ndarray,
        feature_cols: Optional[List[str]] = None,
    ) -> np.ndarray:
        """
        Return raw anomaly scores for each window (lower = more anomalous).

        Parameters
        ----------
        X_windows : np.ndarray, shape (n_samples, window_size, n_features)

        Returns
        -------
        scores : np.ndarray, shape (n_samples,)
        """
        features, _ = self.extract_window_stats(X_windows, feature_cols)
        features_sc = self.scaler.transform(features)
        return self.model.decision_function(features_sc)
