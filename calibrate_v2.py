#!/usr/bin/env python3
"""
Calibrate LSTM v2 Anomaly Thresholds.

Computes reconstruction error distributions on real normal data and
sets Warning / High / Disaster thresholds at chosen percentiles.

Usage:
    python calibrate_v2.py
    python calibrate_v2.py --model models/finetuned_v2/lstm_autoencoder_v2.pt

Output:
    models/finetuned_v2/calibrated_artifacts_v2.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import (
    ZabbixPreprocessingPipeline,
    PreprocessingConfig,
    DEFAULT_FEATURE_COLS,
)

N_FEATURES = len(DEFAULT_FEATURE_COLS)
WINDOW_SIZE = 10
LATENT_DIM = 32
MODEL_DIR = PROJECT_ROOT / 'models' / 'finetuned_v2'
DATA_DIR = PROJECT_ROOT / 'Users' / 'tonydinh' / 'src' / 'data'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Threshold percentiles
WARN_PCTL = 95.0     # p95 → Warning
HIGH_PCTL = 99.0     # p99 → High
DISASTER_PCTL = 99.9  # p99.9 → Disaster


def compute_errors(model, X_sequences):
    """Compute per-window MSE reconstruction error."""
    model.eval()
    X_t = torch.FloatTensor(X_sequences).to(DEVICE)
    batch_size = 256
    all_errors = []

    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size]
            recon = model(batch)
            mse = ((batch - recon) ** 2).mean(dim=(1, 2))
            all_errors.append(mse.cpu().numpy())

    return np.concatenate(all_errors)


def main():
    parser = argparse.ArgumentParser(description="Calibrate LSTM v2 thresholds")
    parser.add_argument('--model', type=str,
                        default=str(MODEL_DIR / 'lstm_autoencoder_v2.pt'))
    args = parser.parse_args()

    print("=" * 65)
    print("  LSTM v2 Threshold Calibration")
    print("=" * 65)

    # Load model
    model = LSTMAutoencoder(
        n_features=N_FEATURES,
        n_timesteps=WINDOW_SIZE,
        latent_dim=LATENT_DIM,
        encoder_units=[64, 32],
        decoder_units=[32, 64],
        dropout_rate=0.2,
    ).to(DEVICE)
    model.load_state_dict(torch.load(args.model, weights_only=True, map_location=DEVICE))
    model.eval()
    print(f"  Model loaded: {args.model}")

    # Load preprocessing pipeline
    pipeline_path = MODEL_DIR / 'preprocessing_pipeline_v2.pkl'
    if pipeline_path.exists():
        pipeline = ZabbixPreprocessingPipeline.load(pipeline_path)
    else:
        print("  WARNING: No saved pipeline found, fitting fresh scaler")
        pipeline = ZabbixPreprocessingPipeline(
            PreprocessingConfig(feature_cols=list(DEFAULT_FEATURE_COLS), window_size=WINDOW_SIZE)
        )

    # Load real CSVs
    csv_files = sorted(DATA_DIR.glob('zabbix_*.csv'))
    csv_files = [f for f in csv_files if 'wide' not in f.name]

    print(f"\n  Loading {len(csv_files)} real CSVs...")
    all_dfs = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        df = pipeline.standardize_columns(df)
        df = pipeline.derive_features(df)
        df = pipeline.handle_missing(df)
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total rows: {len(combined):,}")

    if not pipeline._is_fitted:
        pipeline.fit(combined, verbose=False)

    scaled = pipeline.transform(combined)
    sequences = pipeline.create_sequences(scaled)
    print(f"  Sequences: {sequences.shape}")

    # Compute errors
    print("\n  Computing reconstruction errors...")
    errors = compute_errors(model, sequences)
    print(f"  Error stats: mean={errors.mean():.6f}, std={errors.std():.6f}, "
          f"median={np.median(errors):.6f}, max={errors.max():.6f}")

    # Compute thresholds
    warn_thresh = float(np.percentile(errors, WARN_PCTL))
    high_thresh = float(np.percentile(errors, HIGH_PCTL))
    disaster_thresh = float(np.percentile(errors, DISASTER_PCTL))

    print(f"\n  Thresholds:")
    print(f"    Warning  (p{WARN_PCTL}):    {warn_thresh:.6f}")
    print(f"    High     (p{HIGH_PCTL}):    {high_thresh:.6f}")
    print(f"    Disaster (p{DISASTER_PCTL}):  {disaster_thresh:.6f}")

    # Distribution percentiles for reference
    percentiles = [50, 75, 90, 95, 97, 99, 99.5, 99.9]
    pctl_values = {f"p{p}": float(np.percentile(errors, p)) for p in percentiles}

    # Save
    # The middleware's predictor.load_artifacts expects a unified schema with
    # `hyperparameters`, `feature_cols`, and `calibration` blocks (matching
    # the legacy notebook-trained `calibrated_artifacts.json`).  Embed the
    # same fields here so the v2 file can be used as a drop-in replacement.
    calibration_block = {
        'warning': warn_thresh,
        'high': high_thresh,
        'disaster': disaster_thresh,
    }
    calibration = {
        # ── New v2-only telemetry ──
        'n_features': N_FEATURES,
        'window_size': WINDOW_SIZE,
        'n_sequences': len(sequences),
        'n_csv_files': len(csv_files),
        'error_mean': float(errors.mean()),
        'error_std': float(errors.std()),
        'error_median': float(np.median(errors)),
        'error_max': float(errors.max()),
        'thresholds': calibration_block,
        'percentiles': pctl_values,
        'threshold_config': {
            'warning_percentile': WARN_PCTL,
            'high_percentile': HIGH_PCTL,
            'disaster_percentile': DISASTER_PCTL,
        },

        # ── Schema fields consumed by src.middleware.predictor ──
        'hyperparameters': {
            'n_features': N_FEATURES,
            'window_size': WINDOW_SIZE,
            'latent_dim': LATENT_DIM,
            'encoder_units': [64, 32],
            'decoder_units': [32, 64],
            'dropout_rate': 0.2,
        },
        'feature_cols': list(DEFAULT_FEATURE_COLS),
        # The middleware reads `calibration` first (preferred), then falls
        # back to legacy `threshold_p95` etc. if missing.
        'calibration': calibration_block,
        'threshold_p95': warn_thresh,
        'threshold_p99': high_thresh,
        'threshold_mean_3std': disaster_thresh,
    }

    out_path = MODEL_DIR / 'calibrated_artifacts_v2.json'
    with open(out_path, 'w') as f:
        json.dump(calibration, f, indent=2)

    print(f"\n  Saved: {out_path}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
