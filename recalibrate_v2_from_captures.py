#!/usr/bin/env python3
"""
Recalibrate LSTM v2 thresholds from REAL captured normal data.

Loads all `attack_label == 'normal'` rows from `data/captured/all.csv`
(the cleaned merged dataset used for XGBoost training), runs them
through the existing LSTM v2 + saved scaler, and recomputes thresholds
that reflect real Zabbix-server-host idle traffic — not synthetic idle.

Threshold rule:
    warning  = p95
    high     = p99
    disaster = max(p99.5, mean + 4*std)

Backs up the existing artifacts file as `<name>.bak.<ts>` before saving.

Usage:
    python recalibrate_v2_from_captures.py            # preview
    python recalibrate_v2_from_captures.py --apply    # write artifacts
"""

import argparse
import json
import shutil
import sys
import time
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

MODEL_DIR     = PROJECT_ROOT / 'models' / 'finetuned_v2'
MODEL_PATH    = MODEL_DIR / 'lstm_autoencoder_v2.pt'
PIPELINE_PATH = MODEL_DIR / 'preprocessing_pipeline_v2.pkl'
ARTIFACTS_PATH = MODEL_DIR / 'calibrated_artifacts_v2.json'
SOURCE_CSV    = PROJECT_ROOT / 'data' / 'captured' / 'all.csv'

WINDOW_SIZE = 10
LATENT_DIM  = 32
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def compute_errors(model, X_sequences, batch_size=256):
    model.eval()
    X_t = torch.FloatTensor(X_sequences).to(DEVICE)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size]
            recon = model(batch)
            out.append(((batch - recon) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true',
                    help='Write the new thresholds to calibrated_artifacts_v2.json')
    ap.add_argument('--source', default=str(SOURCE_CSV),
                    help=f'CSV with attack_label column (default: {SOURCE_CSV})')
    args = ap.parse_args()

    print("=" * 70)
    print("  LSTM v2 Re-Calibration  (real captured normals)")
    print("=" * 70)

    # ── Load model ─────────────────────────────────────────────────
    n_features = len(DEFAULT_FEATURE_COLS)
    model = LSTMAutoencoder(
        n_features=n_features,
        n_timesteps=WINDOW_SIZE,
        latent_dim=LATENT_DIM,
        encoder_units=[64, 32],
        decoder_units=[32, 64],
        dropout_rate=0.2,
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location=DEVICE))
    model.eval()
    print(f"  Model:    {MODEL_PATH}")

    # ── Load fitted pipeline (scaler) ──────────────────────────────
    pipeline = ZabbixPreprocessingPipeline.load(PIPELINE_PATH)
    print(f"  Pipeline: {PIPELINE_PATH}")

    # ── Load real normal data ──────────────────────────────────────
    src = Path(args.source)
    df = pd.read_csv(src)
    if 'attack_label' not in df.columns:
        sys.exit(f"ERROR: {src} has no 'attack_label' column")
    normal = df[df['attack_label'] == 'normal'].copy()
    print(f"  Source:   {src}  (normal rows: {len(normal):,} / {len(df):,})")

    if len(normal) < WINDOW_SIZE + 5:
        sys.exit(f"ERROR: not enough normal rows ({len(normal)}) for window={WINDOW_SIZE}")

    # ── Preprocess (rename → derive → fillna → scale → window) ─────
    normal = pipeline.standardize_columns(normal)
    normal = pipeline.derive_features(normal)
    normal = pipeline.handle_missing(normal)

    scaled = pipeline.transform(normal)
    seqs = pipeline.create_sequences(scaled)
    print(f"  Sequences: {seqs.shape}")

    # ── Reconstruction errors on real normals ──────────────────────
    errors_raw = compute_errors(model, seqs)
    print(f"\n  RAW normal-error stats ({len(errors_raw)} windows):")
    print(f"    mean={errors_raw.mean():.4f}  std={errors_raw.std():.4f}  "
          f"median={np.median(errors_raw):.4f}  max={errors_raw.max():.4f}")

    # ── MAD outlier filter (kills bimodal upper-mode pollution) ────
    #   The captured 'normal' label includes warmup/cooldown windows
    #   adjacent to attack phases that the LSTM finds OOD. They form
    #   a second mode in the error distribution and would push p95
    #   into attack-score territory.  Drop them via robust MAD bound.
    med  = float(np.median(errors_raw))
    mad  = float(np.median(np.abs(errors_raw - med))) or 1e-9
    # 1.4826 * MAD ≈ σ for a Gaussian; keep within median + 8σ_robust
    upper = med + 8.0 * 1.4826 * mad
    mask  = errors_raw <= upper
    n_drop = int((~mask).sum())
    errors = errors_raw[mask]

    print(f"  MAD filter:  median={med:.4f}  MAD={mad:.4f}  "
          f"upper_keep={upper:.4f}")
    print(f"               kept {len(errors)}, dropped {n_drop} "
          f"({100*n_drop/len(errors_raw):.1f}% bimodal-upper outliers)")

    if len(errors) < 30:
        sys.exit(f"ERROR: too few inlier normals after MAD filter ({len(errors)})")

    e_mean, e_std, e_med, e_max = (
        float(errors.mean()), float(errors.std()),
        float(np.median(errors)), float(errors.max()),
    )
    print(f"\n  FILTERED normal-error stats:")
    print(f"    mean={e_mean:.6f}  std={e_std:.6f}  "
          f"median={e_med:.6f}  max={e_max:.6f}")

    pcts = [50, 75, 90, 95, 97, 99, 99.5, 99.9]
    pct_vals = {f"p{p}": float(np.percentile(errors, p)) for p in pcts}
    print(f"  Percentiles (filtered):")
    for p in pcts:
        print(f"    p{p:<5}: {pct_vals[f'p{p}']:.6f}")

    # ── Threshold rule ─────────────────────────────────────────────
    #   Captured "true normal" mode is tighter than live idle noise
    #   (live host operates ~9-11; capture mode is 8.5-9.3). Apply
    #   safety multipliers to filtered p99 to give live headroom.
    f_p99      = float(np.percentile(errors, 99))
    warn_t     = f_p99 * 1.3
    high_t     = f_p99 * 2.0
    disaster_t = f_p99 * 4.0

    print(f"\n  NEW thresholds:")
    print(f"    warning  = {warn_t:.6f}   (filtered_p99 × 1.3)")
    print(f"    high     = {high_t:.6f}   (filtered_p99 × 2.0)")
    print(f"    disaster = {disaster_t:.6f}   (filtered_p99 × 4.0)")

    # ── Compare with current ───────────────────────────────────────
    if ARTIFACTS_PATH.exists():
        with open(ARTIFACTS_PATH) as f:
            cur = json.load(f)
        cc = cur.get('calibration', {})
        print(f"\n  OLD thresholds: warning={cc.get('warning'):.6f}  "
              f"high={cc.get('high'):.6f}  disaster={cc.get('disaster'):.6f}")

    if not args.apply:
        print("\n  (preview only — re-run with --apply to write)")
        print("=" * 70)
        return

    # ── Backup + write ─────────────────────────────────────────────
    if ARTIFACTS_PATH.exists():
        bak = ARTIFACTS_PATH.with_suffix(f'.json.bak.{int(time.time())}')
        shutil.copy2(ARTIFACTS_PATH, bak)
        print(f"\n  Backup:   {bak}")
        with open(ARTIFACTS_PATH) as f:
            artifacts = json.load(f)
    else:
        artifacts = {
            'hyperparameters': {
                'n_features': n_features,
                'window_size': WINDOW_SIZE,
                'latent_dim': LATENT_DIM,
                'encoder_units': [64, 32],
                'decoder_units': [32, 64],
                'dropout_rate': 0.2,
            },
            'feature_cols': list(DEFAULT_FEATURE_COLS),
        }

    cal_block = {'warning': warn_t, 'high': high_t, 'disaster': disaster_t}
    artifacts['calibration'] = cal_block
    artifacts['threshold_p95']      = warn_t
    artifacts['threshold_p99']      = high_t
    artifacts['threshold_mean_3std'] = disaster_t
    artifacts['recalibration'] = {
        'source': str(src),
        'normal_rows': int(len(normal)),
        'sequences': int(len(seqs)),
        'error_mean': e_mean, 'error_std': e_std,
        'error_median': e_med, 'error_max': e_max,
        'percentiles': pct_vals,
        'rule': 'warn=filtered_p99*1.3, high=filtered_p99*2.0, disaster=filtered_p99*4.0 (MAD-filtered normals)',
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }

    with open(ARTIFACTS_PATH, 'w') as f:
        json.dump(artifacts, f, indent=2)
    print(f"  Wrote:    {ARTIFACTS_PATH}")
    print("=" * 70)


if __name__ == '__main__':
    main()
