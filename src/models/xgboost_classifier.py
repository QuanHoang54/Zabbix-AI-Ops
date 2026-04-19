"""
XGBoost Attack Classifier — independent module for loading and inference.

Provides a self-contained classifier that:
1. Loads the trained XGBoost model + scaler + artifacts
2. Extracts features from LSTM (latent vector, reconstruction errors, window stats)
3. Predicts attack type with confidence score

Usage:
    from src.models.xgboost_classifier import AttackClassifier

    classifier = AttackClassifier.load(model_dir="Users/tonydinh/models/xgboost")
    result = classifier.classify(lstm_model, X_window, device)
    # result = {'attack_type': 'ddos_flood', 'confidence': 0.98, 'probabilities': {...}}
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import xgboost as xgb


class AttackClassifier:
    """
    Two-stage attack classifier using LSTM features + XGBoost.

    Independently scoped — only requires a trained LSTM model at inference time.
    """

    def __init__(
        self,
        model: xgb.XGBClassifier,
        scaler,
        attack_types: List[str],
        feature_names: List[str],
        feature_config: Dict,
    ):
        self.model = model
        self.scaler = scaler
        self.attack_types = attack_types
        self.feature_names = feature_names
        self.feature_config = feature_config

    @classmethod
    def load(cls, model_dir: str) -> 'AttackClassifier':
        """Load a trained classifier from a directory containing model, scaler, and artifacts."""
        model_dir = Path(model_dir)

        # Load XGBoost model
        model = xgb.XGBClassifier()
        model.load_model(str(model_dir / "xgboost_classifier.json"))

        # Load scaler
        with open(model_dir / "xgboost_scaler.pkl", 'rb') as f:
            scaler = pickle.load(f)

        # Load artifacts
        with open(model_dir / "xgboost_artifacts.json", 'r') as f:
            artifacts = json.load(f)

        return cls(
            model=model,
            scaler=scaler,
            attack_types=artifacts['attack_types'],
            feature_names=artifacts['feature_names'],
            feature_config=artifacts.get('feature_extraction', {}),
        )

    def extract_features(
        self,
        lstm_model: torch.nn.Module,
        X_windows: np.ndarray,
        device: torch.device,
        feature_cols: List[str],
    ) -> np.ndarray:
        """
        Extract XGBoost input features from LSTM Autoencoder.

        Parameters
        ----------
        lstm_model : trained LSTM Autoencoder (must have .encode() and .forward())
        X_windows : np.ndarray, shape (n, window_size, n_features)
        device : torch device
        feature_cols : list of metric feature column names

        Returns
        -------
        np.ndarray, shape (n, n_xgb_features)
        """
        lstm_model.eval()
        X_t = torch.FloatTensor(X_windows).to(device)
        batch_size = 256

        all_latent = []
        all_recon = []

        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                batch = X_t[i:i + batch_size]
                latent = lstm_model.encode(batch)
                recon = lstm_model(batch)
                all_latent.append(latent.cpu().numpy())
                all_recon.append(recon.cpu().numpy())

        latent_arr = np.concatenate(all_latent, axis=0)
        recon_arr = np.concatenate(all_recon, axis=0)

        # Per-feature MSE (averaged over timesteps)
        per_feat_err = ((X_windows - recon_arr) ** 2).mean(axis=1)

        # Window statistics
        win_mean = X_windows.mean(axis=1)
        win_std = X_windows.std(axis=1)
        win_max = X_windows.max(axis=1)

        use_latent = self.feature_config.get('use_latent', True)
        use_errors = self.feature_config.get('use_errors', True)
        use_stats = self.feature_config.get('use_stats', True)

        parts = []
        if use_latent:
            parts.append(latent_arr)
        if use_errors:
            parts.append(per_feat_err)
        if use_stats:
            parts.append(win_mean)
            parts.append(win_std)
            parts.append(win_max)

        return np.concatenate(parts, axis=1)

    def classify(
        self,
        lstm_model: torch.nn.Module,
        X_windows: np.ndarray,
        device: torch.device,
        feature_cols: List[str],
    ) -> List[Dict]:
        """
        Classify attack type for each window.

        Parameters
        ----------
        lstm_model : trained LSTM Autoencoder
        X_windows : np.ndarray, shape (n, window_size, n_features)
        device : torch device
        feature_cols : list of metric feature column names

        Returns
        -------
        list of dicts, each with:
            attack_type : str
            attack_type_idx : int
            confidence : float
            probabilities : dict[str, float]
        """
        features = self.extract_features(lstm_model, X_windows, device, feature_cols)
        features_sc = self.scaler.transform(features)

        preds = self.model.predict(features_sc)
        probas = self.model.predict_proba(features_sc)

        results = []
        for pred, proba in zip(preds, probas):
            pred_idx = int(pred)
            results.append({
                'attack_type': self.attack_types[pred_idx],
                'attack_type_idx': pred_idx,
                'confidence': float(proba[pred_idx]),
                'probabilities': {
                    self.attack_types[i]: float(p) for i, p in enumerate(proba)
                },
            })
        return results
