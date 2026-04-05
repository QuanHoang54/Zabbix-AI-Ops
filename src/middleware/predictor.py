"""
Model loading, inference, and severity classification.
"""

import json
import logging
import pickle
from typing import Dict, List, Optional

import numpy as np
import torch

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import ZABBIX_COLUMN_MAP
from src.middleware.config import MODEL_PATH, ARTIFACTS_PATH, PIPELINE_PATH, XGBOOST_DIR, ENABLE_XGBOOST

logger = logging.getLogger(__name__)


def load_artifacts(artifacts_path=None) -> Dict:
    """Load training artifacts (thresholds, hyperparameters, feature cols)."""
    path = artifacts_path or ARTIFACTS_PATH
    with open(path, 'r') as f:
        artifacts = json.load(f)

    hp = artifacts['hyperparameters']
    thresholds = {
        'warning': artifacts['threshold_p95'],
        'high': artifacts['threshold_p99'],
        'disaster': artifacts['threshold_mean_3std'],
    }
    return {
        'hyperparameters': hp,
        'feature_cols': artifacts['feature_cols'],
        'thresholds': thresholds,
    }


def load_model(artifacts: Dict, model_path=None, device=None) -> torch.nn.Module:
    """Load the trained LSTM Autoencoder model."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    path = model_path or MODEL_PATH
    hp = artifacts['hyperparameters']

    model = LSTMAutoencoder(
        n_features=hp['n_features'],
        n_timesteps=hp['window_size'],
        encoder_units=hp['encoder_units'],
        decoder_units=hp['decoder_units'],
        latent_dim=hp['latent_dim'],
        dropout_rate=hp['dropout_rate'],
    ).to(device)

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_scaler(pipeline_path=None):
    """Load the fitted StandardScaler from the saved pipeline."""
    import sys
    # Register PreprocessingConfig in __main__ for pickle compatibility
    # (the pipeline was saved from a notebook where this class was in __main__)
    import __main__
    if not hasattr(__main__, 'PreprocessingConfig'):
        from src.pipeline.preprocessing import PreprocessingConfig as _PC
        __main__.PreprocessingConfig = _PC

    path = pipeline_path or PIPELINE_PATH
    with open(path, 'rb') as f:
        pipeline_data = pickle.load(f)
    return pipeline_data['scaler']


def preprocess(df_api, scaler, feature_cols: List[str], window_size: int):
    """
    Preprocess a raw API DataFrame into LSTM-ready sequences.

    Steps: column rename → feature derivation → ffill/bfill → scale → sliding window

    Returns
    -------
    sequences : np.ndarray, shape (n_sequences, window_size, n_features)
    df_processed : pd.DataFrame
    """
    import pandas as pd

    existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df_api.columns}
    df = df_api.rename(columns=existing)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Derive memory used %
    if all(c in df.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
        df['mem_used_bytes'] = df['mem_total_bytes'] - df['mem_available_bytes']
        df['mem_used_pct'] = (df['mem_used_bytes'] / df['mem_total_bytes']) * 100

    # Derive swap used %
    if all(c in df.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
        df['swap_used_bytes'] = df['swap_total_bytes'] - df['swap_free_bytes']
        df['swap_used_pct'] = np.where(
            df['swap_total_bytes'] > 0,
            (df['swap_used_bytes'] / df['swap_total_bytes']) * 100, 0
        )

    df[feature_cols] = df[feature_cols].ffill().bfill()
    scaled = scaler.transform(df[feature_cols].values)
    seqs = [scaled[i:i + window_size] for i in range(len(scaled) - window_size + 1)]
    return np.array(seqs), df


def predict(model, sequences: np.ndarray, device, thresholds: Dict) -> List[Dict]:
    """
    Run LSTM inference and classify anomaly severity.

    Returns list of dicts with: anomaly_score, is_anomaly, severity, severity_code
    """
    model.eval()
    tensor = torch.FloatTensor(sequences).to(device)
    with torch.no_grad():
        recon = model(tensor)
        errors = ((tensor - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()

    results = []
    for err in errors:
        if err > thresholds['disaster']:
            sev, code = 'Disaster', 3
        elif err > thresholds['high']:
            sev, code = 'High', 2
        elif err > thresholds['warning']:
            sev, code = 'Warning', 1
        else:
            sev, code = 'Normal', 0

        results.append({
            'anomaly_score': float(err),
            'is_anomaly': code > 0,
            'severity': sev,
            'severity_code': code,
        })
    return results


# ══════════════════════════════════════════════════════════════════
# Stage 2 — XGBoost Attack Classification
# ══════════════════════════════════════════════════════════════════

def load_classifier(xgboost_dir=None) -> Optional['AttackClassifier']:
    """Load the XGBoost attack classifier. Returns None if disabled or missing."""
    if not ENABLE_XGBOOST:
        logger.info("XGBoost classifier disabled via config")
        return None

    from src.models.xgboost_classifier import AttackClassifier
    model_dir = str(xgboost_dir or XGBOOST_DIR)
    try:
        classifier = AttackClassifier.load(model_dir)
        logger.info(f"XGBoost classifier loaded ({len(classifier.attack_types)} classes)")
        return classifier
    except FileNotFoundError as e:
        logger.warning(f"XGBoost model not found at {model_dir}: {e}")
        return None


def classify_attack(
    classifier,
    lstm_model: torch.nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    feature_cols: List[str],
) -> List[Dict]:
    """
    Run XGBoost attack classification on anomalous windows.

    Returns list of dicts with: attack_type, confidence, probabilities
    """
    return classifier.classify(lstm_model, sequences, device, feature_cols)
