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
    """Load training artifacts (thresholds, hyperparameters, feature cols).

    Uses calibrated thresholds from ``calibration`` block if present,
    otherwise falls back to legacy percentile-based thresholds.
    """
    path = artifacts_path or ARTIFACTS_PATH
    with open(path, 'r') as f:
        artifacts = json.load(f)

    hp = artifacts['hyperparameters']

    # Prefer calibrated thresholds (from calibrate_thresholds.py)
    cal = artifacts.get('calibration')
    if cal:
        thresholds = {
            'warning': cal['warning'],
            'high': cal['high'],
            'disaster': cal['disaster'],
        }
        logger.info("Using calibrated thresholds: warning=%.4f high=%.4f disaster=%.4f",
                    thresholds['warning'], thresholds['high'], thresholds['disaster'])
    else:
        thresholds = {
            'warning': artifacts['threshold_p95'],
            'high': artifacts['threshold_p99'],
            'disaster': artifacts['threshold_mean_3std'],
        }
        logger.info("Using legacy thresholds (idle-only): warning=%.4f high=%.4f disaster=%.4f",
                    thresholds['warning'], thresholds['high'], thresholds['disaster'])

    # Optional env overrides (Tier-1 mitigation for too-sensitive defaults).
    # Set ANOMALY_THRESHOLD_WARNING / _HIGH / _DISASTER in .env to override.
    import os as _os
    for _key, _env in (('warning', 'ANOMALY_THRESHOLD_WARNING'),
                       ('high',    'ANOMALY_THRESHOLD_HIGH'),
                       ('disaster','ANOMALY_THRESHOLD_DISASTER')):
        _val = _os.getenv(_env, '').strip()
        if _val:
            try:
                thresholds[_key] = float(_val)
                logger.info("Threshold override %s = %.4f (from %s)", _key, thresholds[_key], _env)
            except ValueError:
                logger.warning("Invalid %s=%r (ignored)", _env, _val)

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

    # Add any feature columns that the host doesn't expose (e.g. Apache log
    # features on a non-web host) as zero so the LSTM still gets a full vector.
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df[feature_cols] = df[feature_cols].ffill().bfill().fillna(0.0)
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
# Temporal Smoothing — prevent single-spike false alarms
# ══════════════════════════════════════════════════════════════════

class SeveritySmoother:
    """Require sustained anomalies before escalating severity.

    Keeps a sliding window of recent severity codes.  The *smoothed*
    severity is the maximum code that appears at least ``min_hits``
    times in the last ``window`` observations.

    An **emergency bypass** skips smoothing for catastrophic spikes:
    if ``raw_score > disaster_threshold * emergency_multiplier``, the
    raw severity is returned immediately (history is still updated).

    Parameters
    ----------
    window : int
        Number of recent predictions to consider (default: 3).
    min_hits : int
        Minimum consecutive-ish hits at a severity level to confirm it
        (default: 2).  A single spike gets downgraded.
    disaster_threshold : float, optional
        The MSE value of the Disaster band. Required for the emergency
        bypass to fire.  If None, bypass is disabled.
    emergency_multiplier : float
        Bypass smoothing when ``raw_score > disaster_threshold * multiplier``
        (default: 10.0). Caught real DDoS captures sit at ~94000x; ambient
        noise spikes stay <2x. 10x is the safe middle.
    """

    _SEV_NAMES = {0: 'Normal', 1: 'Warning', 2: 'High', 3: 'Disaster'}

    def __init__(self, window: int = 3, min_hits: int = 2,
                 disaster_threshold: Optional[float] = None,
                 emergency_multiplier: float = 10.0):
        self.window = window
        self.min_hits = min_hits
        self.disaster_threshold = disaster_threshold
        self.emergency_multiplier = emergency_multiplier
        self._history: List[int] = []

    def smooth(self, prediction: Dict) -> Dict:
        """Apply temporal smoothing to a single prediction dict.

        Adds ``raw_severity`` / ``raw_severity_code`` with the original
        values, and updates ``severity`` / ``severity_code`` to the
        smoothed result.
        """
        raw_code = prediction['severity_code']
        self._history.append(raw_code)
        if len(self._history) > self.window:
            self._history = self._history[-self.window:]

        # ── Emergency bypass: catastrophic spike → trust it immediately ──
        emergency = False
        if (self.disaster_threshold is not None
                and raw_code == 3
                and prediction.get('anomaly_score', 0.0)
                    > self.disaster_threshold * self.emergency_multiplier):
            smoothed_code = 3
            emergency = True
        else:
            # Find the highest severity that has enough support
            smoothed_code = 0
            for code in range(3, -1, -1):
                if self._history.count(code) >= self.min_hits:
                    smoothed_code = code
                    break
                # Also count *higher* codes as support for lower levels
                count_at_or_above = sum(1 for c in self._history if c >= code)
                if count_at_or_above >= self.min_hits:
                    smoothed_code = code
                    break

        smoothed = prediction.copy()
        smoothed['raw_severity'] = prediction['severity']
        smoothed['raw_severity_code'] = raw_code
        smoothed['severity'] = self._SEV_NAMES[smoothed_code]
        smoothed['severity_code'] = smoothed_code
        smoothed['is_anomaly'] = smoothed_code > 0
        smoothed['emergency_bypass'] = emergency
        return smoothed

    def reset(self) -> None:
        """Clear the sliding history (post-alert "fresh start")."""
        self._history.clear()


# ══════════════════════════════════════════════════════════════════
# Per-feature reconstruction-error attribution (alert explainability)
# ══════════════════════════════════════════════════════════════════

def compute_feature_attribution(
    model: torch.nn.Module,
    sequence: np.ndarray,
    device: torch.device,
    feature_cols: List[str],
    top_k: int = 3,
) -> List[Dict]:
    """Run a single forward pass and return the top-k features that
    contributed most to the reconstruction error.

    Cheap (one tensor copy + forward), called only when a smoothed
    alert fires so the cost is negligible.

    Returns a list like:
      [{"feature": "proc_num", "error": 12.34, "share": 0.44}, ...]
    """
    if sequence.ndim == 2:
        sequence = sequence[None, ...]
    model.eval()
    t = torch.FloatTensor(sequence).to(device)
    with torch.no_grad():
        recon = model(t)
        per_feat = ((t - recon) ** 2).mean(dim=1).cpu().numpy()[0]  # (n_features,)
    total = float(per_feat.sum()) or 1.0
    order = np.argsort(per_feat)[::-1][:top_k]
    return [
        {
            'feature': feature_cols[i] if i < len(feature_cols) else f'f{i}',
            'error': float(per_feat[i]),
            'share': float(per_feat[i] / total),
        }
        for i in order
    ]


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
    sequences_raw: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Run XGBoost attack classification on anomalous windows.

    Parameters
    ----------
    sequences_raw : optional ndarray with the same shape as ``sequences`` but
        in raw (un-scaled) units. When provided, enables baseline-aware
        signature gating that demotes predictions whose signature features
        are not actually elevated above the normal baseline.

    Returns list of dicts with: attack_type, confidence, probabilities, etc.
    """
    return classifier.classify(
        lstm_model, sequences, device, feature_cols,
        X_windows_raw=sequences_raw,
    )
